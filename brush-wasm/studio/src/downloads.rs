//! Download destination helpers for the WebView (`~/Downloads`, unique names).

use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Max file name length in bytes (well under the 255-byte APFS/ext4 limit,
/// leaving room for a ` (n)` dedup suffix).
const MAX_NAME_BYTES: usize = 180;

fn downloads_dir_with(xdg_download: Option<&std::ffi::OsStr>, home: Option<&std::ffi::OsStr>) -> PathBuf {
    if let Some(dir) = xdg_download.filter(|v| !v.is_empty()) {
        let p = Path::new(dir);
        if p.is_absolute() {
            return p.to_path_buf();
        }
    }
    home.filter(|h| !h.is_empty())
        .map(|h| PathBuf::from(h).join("Downloads"))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default())
}

/// `$XDG_DOWNLOAD_DIR` (if set and absolute), else `$HOME/Downloads`, or the
/// current directory if neither is set. On Windows: `%USERPROFILE%\Downloads`.
pub fn downloads_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        let home = std::env::var_os("USERPROFILE")
            .filter(|h| !h.is_empty())
            .or_else(|| std::env::var_os("HOME"));
        downloads_dir_with(None, home.as_deref())
    }
    #[cfg(not(target_os = "windows"))]
    {
        downloads_dir_with(std::env::var_os("XDG_DOWNLOAD_DIR").as_deref(), std::env::var_os("HOME").as_deref())
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && bytes[i + 1..i + 3].iter().all(u8::is_ascii_hexdigit)
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(v) = u8::from_str_radix(hex, 16)
        {
            out.push(v);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// File name from a URL's last path segment (query/fragment stripped).
/// `data:` and `blob:` URLs carry no usable name.
pub fn filename_from_url(url: &str) -> Option<String> {
    let no_frag = url.split('#').next().unwrap_or(url);
    let no_query = no_frag.split('?').next().unwrap_or(no_frag);
    let scheme = no_query.get(..5).map(str::to_ascii_lowercase);
    if matches!(scheme.as_deref(), Some("data:" | "blob:")) {
        return None;
    }
    let path = no_query.split_once("://").map(|(_, rest)| rest.split_once('/').map(|(_, p)| p).unwrap_or("")).unwrap_or(no_query);
    let seg = path.rsplit('/').find(|s| !s.is_empty())?;
    let name = sanitize_filename(&percent_decode(seg));
    (!name.is_empty()).then_some(name)
}

/// Strip path separators, Windows-illegal characters, control characters,
/// leading dots/whitespace, and trailing dots/whitespace; cap length at
/// `MAX_NAME_BYTES`, keeping a short extension.
pub fn sanitize_filename(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|c| {
            if matches!(c, '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*') || c.is_control() {
                '_'
            } else {
                c
            }
        })
        .collect();
    let mut s = cleaned.trim();
    while let Some(rest) = s.strip_prefix('.') {
        s = rest.trim_start();
    }
    let s = s.trim_end_matches(|c: char| c == '.' || c.is_whitespace());
    truncate_name(s, MAX_NAME_BYTES)
}

/// Largest prefix of `s` that fits in `max` bytes on a char boundary.
fn prefix_bytes(s: &str, max: usize) -> &str {
    let mut end = max.min(s.len());
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn truncate_name(name: &str, max: usize) -> String {
    if name.len() <= max {
        return name.to_string();
    }
    // Keep a short extension (`.ply`, `.mp4`, ...) intact.
    let ext = name.rfind('.').filter(|&i| i > 0 && name.len() - i <= 16).map(|i| &name[i..]).unwrap_or("");
    let stem = &name[..name.len() - ext.len()];
    let stem = prefix_bytes(stem, max - ext.len()).trim_end_matches(|c: char| c == '.' || c.is_whitespace());
    format!("{stem}{ext}")
}

/// `dir/name`, or `dir/stem (n).ext` with the smallest free `n`.
#[cfg(test)]
pub fn unique_path(dir: &Path, name: &str) -> PathBuf {
    reserve_unique_path(dir, name, &HashSet::new())
}

/// Like `unique_path`, but also skips paths in `active` (downloads that are
/// in flight but not yet on disk), so concurrent downloads never collide.
pub fn reserve_unique_path(dir: &Path, name: &str, active: &HashSet<PathBuf>) -> PathBuf {
    let free = |p: &PathBuf| !p.exists() && !active.contains(p);
    let first = dir.join(name);
    if free(&first) {
        return first;
    }
    let p = Path::new(name);
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| name.to_string());
    let ext = p.extension().map(|e| format!(".{}", e.to_string_lossy())).unwrap_or_default();
    (1..)
        .map(|n| dir.join(format!("{stem} ({n}){ext}")))
        .find(free)
        .expect("unbounded search")
}

/// Final destination for a download: the WebView's suggested name (if any),
/// else the URL's file name, made unique inside `dir` and against `active`.
pub fn download_destination(dir: &Path, url: &str, suggested: Option<&Path>, active: &HashSet<PathBuf>) -> PathBuf {
    let name = suggested
        .and_then(|p| p.file_name())
        .map(|n| sanitize_filename(&n.to_string_lossy()))
        .filter(|n| !n.is_empty())
        .or_else(|| filename_from_url(url))
        .unwrap_or_else(|| "download".to_string());
    reserve_unique_path(dir, &name, active)
}

/// `url` shortened for logs (data: URLs can be megabytes).
pub fn loggable_url(url: &str) -> String {
    const MAX: usize = 120;
    if url.len() <= MAX {
        url.to_string()
    } else {
        format!("{}… ({} bytes)", prefix_bytes(url, MAX), url.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mvsplat-dl-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn dedups_with_counter_before_last_extension() {
        let d = tmpdir("dedup");
        assert_eq!(unique_path(&d, "scene.yup.ply"), d.join("scene.yup.ply"));
        fs::write(d.join("scene.yup.ply"), b"").unwrap();
        assert_eq!(unique_path(&d, "scene.yup.ply"), d.join("scene.yup (1).ply"));
        fs::write(d.join("scene.yup (1).ply"), b"").unwrap();
        assert_eq!(unique_path(&d, "scene.yup.ply"), d.join("scene.yup (2).ply"));
        fs::write(d.join("README"), b"").unwrap();
        assert_eq!(unique_path(&d, "README"), d.join("README (1)"));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn filename_from_urls() {
        assert_eq!(filename_from_url("http://127.0.0.1:5000/api/jobs/abc/scene.ply?dl=1").as_deref(), Some("scene.ply"));
        assert_eq!(filename_from_url("http://h/files/My%20Scene.ply#x").as_deref(), Some("My Scene.ply"));
        assert_eq!(filename_from_url("http://h/").as_deref(), None);
        assert_eq!(filename_from_url("http://h/a/..%2F..%2Fetc").as_deref(), Some("_.._etc"));
    }

    #[test]
    fn destination_prefers_suggested_name() {
        let d = tmpdir("dest");
        let none = HashSet::new();
        let got = download_destination(&d, "http://h/x/blob", Some(Path::new("/Users/x/Downloads/Apfel.ply")), &none);
        assert_eq!(got, d.join("Apfel.ply"));
        let got = download_destination(&d, "http://h/x/scene.ply", None, &none);
        assert_eq!(got, d.join("scene.ply"));
        let got = download_destination(&d, "blob:http://h/", None, &none);
        assert_eq!(got, d.join("download"));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn sanitizes_hidden_and_separators() {
        assert_eq!(sanitize_filename("../../.bashrc"), "_.._.bashrc");
        assert_eq!(sanitize_filename(".hidden"), "hidden");
        assert_eq!(sanitize_filename("a\nb"), "a_b");
        assert_eq!(sanitize_filename(". .foo"), "foo");
        assert_eq!(sanitize_filename(" . . "), "");
    }

    #[test]
    fn sanitizes_windows_illegal_chars_and_trailing_dots() {
        assert_eq!(sanitize_filename(r#"a<b>c:d"e|f?g*h.ply... "#), "a_b_c_d_e_f_g_h.ply");
        assert_eq!(sanitize_filename("scene. . "), "scene");
        assert_eq!(sanitize_filename("..."), "");
    }

    #[test]
    fn caps_long_names_on_char_boundaries() {
        let long = format!("{}.ply", "ä".repeat(200));
        let s = sanitize_filename(&long);
        assert!(s.len() <= MAX_NAME_BYTES, "{}", s.len());
        assert!(s.ends_with(".ply"));
        let no_ext = "x".repeat(400);
        assert_eq!(sanitize_filename(&no_ext).len(), MAX_NAME_BYTES);
    }

    #[test]
    fn rejects_data_and_blob_urls_and_bad_escapes() {
        assert_eq!(filename_from_url("data:text/plain;base64,aGk=/x.txt"), None);
        assert_eq!(filename_from_url("BLOB:http://h/uuid"), None);
        assert_eq!(filename_from_url("http://h/a%+fb").as_deref(), Some("a%+fb"));
        assert_eq!(filename_from_url("http://h/a%2").as_deref(), Some("a%2"));
    }

    #[test]
    fn concurrent_reservations_differ() {
        let d = tmpdir("reserve");
        let mut active = HashSet::new();
        let a = download_destination(&d, "http://h/scene.ply", None, &active);
        active.insert(a.clone());
        let b = download_destination(&d, "http://h/scene.ply", None, &active);
        assert_eq!(a, d.join("scene.ply"));
        assert_eq!(b, d.join("scene (1).ply"));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn long_urls_are_truncated_for_logs() {
        let url = format!("data:application/octet-stream;base64,{}", "A".repeat(5000));
        let l = loggable_url(&url);
        assert!(l.len() < 200);
        assert_eq!(loggable_url("http://h/x"), "http://h/x");
    }

    #[cfg(unix)]
    #[test]
    fn downloads_dir_honours_absolute_xdg_else_home() {
        use std::ffi::OsStr;
        assert_eq!(
            downloads_dir_with(Some(OsStr::new("/mnt/dl")), Some(OsStr::new("/home/u"))),
            PathBuf::from("/mnt/dl")
        );
        assert_eq!(
            downloads_dir_with(Some(OsStr::new("relative/dl")), Some(OsStr::new("/home/u"))),
            PathBuf::from("/home/u/Downloads")
        );
        assert_eq!(
            downloads_dir_with(Some(OsStr::new("")), Some(OsStr::new("/home/u"))),
            PathBuf::from("/home/u/Downloads")
        );
        assert_eq!(
            downloads_dir_with(None, Some(OsStr::new("/home/u"))),
            PathBuf::from("/home/u/Downloads")
        );
    }
}
