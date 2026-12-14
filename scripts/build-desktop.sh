#!/usr/bin/env bash
# Build the Sweetsplat desktop app:
#   1. web UI (npm run build)
#   2. native shell + Brush/Metal trainer (cargo build --release -p mvsplat-studio)
#   3. "Sweetsplat.app" bundle next to this project (launches the release binary)
#
# --standalone builds a self-contained bundle in dist-app/ instead: it embeds a
# Python runtime with all backend dependencies, the built web UI and the demo
# images, needs no checkout or uv at runtime, and is zipped for a release.
#
# Usage: scripts/build-desktop.sh [--skip-web] [--skip-cargo] [--skip-probe] [--standalone]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRUSH="$ROOT/brush-wasm"
TARGET_DIR="${CARGO_TARGET_DIR:-$BRUSH/target}"
# cargo (run from $BRUSH) resolves a relative CARGO_TARGET_DIR against $BRUSH.
[[ "$TARGET_DIR" == /* ]] || TARGET_DIR="$BRUSH/$TARGET_DIR"
BIN="$TARGET_DIR/release/mvsplat-studio"
PROBE_TIMEOUT_S=30
PY_VERSION=3.12
export PATH="$HOME/.cargo/bin:$PATH"

skip_web=0
skip_cargo=0
skip_probe=0
standalone=0
for arg in "$@"; do
  case "$arg" in
    --skip-web) skip_web=1 ;;
    --skip-cargo) skip_cargo=1 ;;
    --skip-probe) skip_probe=1 ;;
    --standalone) standalone=1 ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

if [[ $standalone -eq 1 ]]; then
  APP="$ROOT/dist-app/Sweetsplat.app"
  mkdir -p "$ROOT/dist-app"
else
  APP="$ROOT/Sweetsplat.app"
fi
STAGING="$APP.staging"

if [[ $skip_web -eq 0 ]]; then
  echo "==> Building web UI"
  (cd "$ROOT/web" && { [[ -d node_modules ]] || npm ci; } && npm run build)
fi

if [[ $skip_cargo -eq 0 ]]; then
  echo "==> Building mvsplat-studio (release)"
  # Release only: the debug profile would duplicate the multi-GB burn/wgpu cache.
  (cd "$BRUSH" && cargo build --release -p mvsplat-studio)
fi

[[ -x "$BIN" ]] || { echo "missing $BIN" >&2; exit 1; }

if [[ $skip_probe -eq 0 ]]; then
  echo "==> Probing GPU (timeout ${PROBE_TIMEOUT_S}s)"
  # perl's alarm survives exec, so a hung GPU probe is killed by SIGALRM.
  perl -e 'alarm shift; exec @ARGV or die "exec: $!\n"' "$PROBE_TIMEOUT_S" "$BIN" probe \
    || echo "warning: GPU probe failed or timed out; native training will be unavailable" >&2
fi

# Assemble in a staging dir; the live bundle is replaced only once complete.
echo "==> Assembling $APP"
rm -rf "$STAGING"
trap 'rm -rf "$STAGING"' EXIT
mkdir -p "$STAGING/Contents/MacOS" "$STAGING/Contents/Resources"

VERSION="$(grep -m1 '^version' "$BRUSH/studio/Cargo.toml" | sed -E 's/.*"(.*)".*/\1/')"
MIN_MACOS=12.0

if [[ $standalone -eq 1 ]]; then
  # Self-contained project root at Contents/Resources/app (found by the shell
  # before any checkout). `.venv` is a relocatable python-build-standalone
  # interpreter with the locked dependencies installed straight into it.
  echo "==> Embedding Python $PY_VERSION and backend dependencies"
  [[ -f "$ROOT/web/dist/index.html" ]] || { echo "missing web/dist (run without --skip-web)" >&2; exit 1; }
  APPDIR="$STAGING/Contents/Resources/app"
  PYDIR="$APPDIR/.venv"
  mkdir -p "$APPDIR/src" "$APPDIR/web" "$APPDIR/examples"
  uv python install "$PY_VERSION" >/dev/null
  BASE_PY="$(uv python find --managed-python "$PY_VERSION")"
  BASE_PREFIX="$("$BASE_PY" -c 'import sys; print(sys.base_prefix)')"
  ditto "$BASE_PREFIX" "$PYDIR"
  PY="$PYDIR/bin/python$PY_VERSION"
  [[ -e "$PYDIR/bin/python" ]] || ln -s "python$PY_VERSION" "$PYDIR/bin/python"
  REQS="$(mktemp)"
  (cd "$ROOT" && uv export --frozen --no-dev --no-emit-project --no-hashes --quiet -o "$REQS")
  uv pip install --quiet --python "$PY" --break-system-packages -r "$REQS"
  rm -f "$REQS"
  SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
  # site-packages -> python3.x -> lib -> .venv -> app; resolved relative to SITE.
  printf '../../../../src\n' > "$SITE/sweetsplat.pth"
  # uv records its install prefix in the build config; restore the neutral
  # python-build-standalone value so no local path ships.
  for f in "$PYDIR"/lib/python$PY_VERSION/_sysconfigdata_*.py; do
    PREFIX_FROM="$BASE_PREFIX" perl -pi -e 's/\Q$ENV{PREFIX_FROM}\E/\/install/g' "$f"
  done
  rm -f "$PYDIR"/lib/python$PY_VERSION/__pycache__/_sysconfigdata_*.pyc

  # Console scripts carry absolute shebangs into this build dir; the shell
  # starts the backend as `python -m multiview_splat.cli`.
  find "$PYDIR/bin" -mindepth 1 \( -type f -o -type l \) ! -name 'python*' -delete
  rm -f "$PYDIR"/bin/python*-config
  rm -rf "$PYDIR/lib/python$PY_VERSION/test" "$PYDIR/lib/python$PY_VERSION/idlelib" \
    "$PYDIR/lib/python$PY_VERSION/tkinter" "$PYDIR/lib/python$PY_VERSION/turtledemo" \
    "$PYDIR"/lib/tcl* "$PYDIR"/lib/tk* "$PYDIR"/lib/itcl* "$PYDIR/share"

  ditto "$ROOT/src/multiview_splat" "$APPDIR/src/multiview_splat"
  ditto "$ROOT/web/dist" "$APPDIR/web/dist"
  ditto "$ROOT/examples/fruits" "$APPDIR/examples/fruits"
  ditto "$ROOT/configs" "$APPDIR/configs"
  cp -f "$ROOT/pyproject.toml" "$ROOT/LICENSE" "$APPDIR/"
  find "$APPDIR" -name __pycache__ -type d -prune -exec rm -rf {} +

  # Precompile so launches don't recompile torch; record install paths, not
  # this build dir, as source names.
  "$PY" -m compileall -q -j 0 -s "$APPDIR" -p "/Applications/Sweetsplat.app/Contents/Resources/app" \
    "$APPDIR/src" "$SITE" >/dev/null

  # Match the newest macOS any bundled wheel requires.
  for wheel in "$SITE"/*.dist-info/WHEEL; do
    grep -oE 'macosx_[0-9]+_[0-9]+' "$wheel" || true
  done | sed -E 's/macosx_([0-9]+)_([0-9]+)/\1.\2/' | while read -r v; do
    printf '%s\n' "$v"
  done > "$STAGING/min_versions.txt"
  printf '%s\n' "$MIN_MACOS" >> "$STAGING/min_versions.txt"
  MIN_MACOS="$(sort -t. -k1,1n -k2,2n "$STAGING/min_versions.txt" | tail -1)"
  rm -f "$STAGING/min_versions.txt"
fi

cat > "$STAGING/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Sweetsplat</string>
  <key>CFBundleDisplayName</key><string>Sweetsplat</string>
  <key>CFBundleIdentifier</key><string>io.github.krullmensch.sweetsplat</string>
  <key>CFBundleVersion</key><string>${VERSION}</string>
  <key>CFBundleShortVersionString</key><string>${VERSION}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleExecutable</key><string>mvsplat-studio</string>
  <key>CFBundleIconFile</key><string>Sweetsplat</string>
  <key>LSMinimumSystemVersion</key><string>${MIN_MACOS}</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSRequiresAquaSystemAppearance</key><false/>
  <key>LSApplicationCategoryType</key><string>public.app-category.graphics-design</string>
</dict>
</plist>
PLIST

cp -f "$BIN" "$STAGING/Contents/MacOS/mvsplat-studio"
chmod +x "$STAGING/Contents/MacOS/mvsplat-studio"
if [[ $standalone -eq 1 ]]; then
  # Panic locations embed $HOME/.cargo/... paths; blank the user name
  # (same length, so the binary layout is unchanged) before signing.
  if [[ "$HOME" == /Users/* ]]; then
    user_part="${HOME#/Users/}"
    blank="$(printf '%*s' "${#user_part}" '' | tr ' ' x)"
    HOME_FROM="$HOME/" HOME_TO="/Users/$blank/" perl -0777 -pi -e 's/\Q$ENV{HOME_FROM}\E/$ENV{HOME_TO}/g' \
      "$STAGING/Contents/MacOS/mvsplat-studio"
  fi
else
  printf '%s\n' "$ROOT" > "$STAGING/Contents/Resources/project_root.txt"
fi
cp -f "$ROOT/assets/Sweetsplat.icns" "$STAGING/Contents/Resources/Sweetsplat.icns"

if command -v codesign >/dev/null 2>&1; then
  # Inside-out ad-hoc signing (`--deep` is deprecated): nested code, binary, then bundle.
  if [[ $standalone -eq 1 ]]; then
    echo "==> Signing embedded Python"
    find "$STAGING/Contents/Resources/app/.venv" -type f \( -name '*.so' -o -name '*.dylib' -o -name "python$PY_VERSION" \) \
      -exec codesign --force --sign - {} + >/dev/null 2>&1
  fi
  codesign --force --sign - "$STAGING/Contents/MacOS/mvsplat-studio" \
    && codesign --force --sign - "$STAGING" \
    || echo "warning: ad-hoc codesign failed" >&2
fi

rm -rf "$APP"
mv "$STAGING" "$APP"
trap - EXIT

if [[ $standalone -eq 1 ]]; then
  ZIP="$ROOT/dist-app/Sweetsplat-$VERSION-macos-arm64.zip"
  echo "==> Zipping $ZIP"
  rm -f "$ZIP"
  ditto -c -k --keepParent "$APP" "$ZIP"
  du -sh "$APP" "$ZIP"
fi

echo "==> Done: open \"$APP\""
