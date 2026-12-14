#!/usr/bin/env bash
# Build the Sweetsplat desktop app:
#   1. web UI (npm run build)
#   2. native shell + Brush/Metal trainer (cargo build --release -p mvsplat-studio)
#   3. "Sweetsplat.app" bundle next to this project (launches the release binary)
#
# Usage: scripts/build-desktop.sh [--skip-web] [--skip-cargo] [--skip-probe]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BRUSH="$ROOT/brush-wasm"
TARGET_DIR="${CARGO_TARGET_DIR:-$BRUSH/target}"
# cargo (run from $BRUSH) resolves a relative CARGO_TARGET_DIR against $BRUSH.
[[ "$TARGET_DIR" == /* ]] || TARGET_DIR="$BRUSH/$TARGET_DIR"
BIN="$TARGET_DIR/release/mvsplat-studio"
APP="$ROOT/Sweetsplat.app"
STAGING="$APP.staging"
PROBE_TIMEOUT_S=30
export PATH="$HOME/.cargo/bin:$PATH"

skip_web=0
skip_cargo=0
skip_probe=0
for arg in "$@"; do
  case "$arg" in
    --skip-web) skip_web=1 ;;
    --skip-cargo) skip_cargo=1 ;;
    --skip-probe) skip_probe=1 ;;
    -h|--help) sed -n '2,7p' "$0"; exit 0 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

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
  <key>LSMinimumSystemVersion</key><string>12.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSRequiresAquaSystemAppearance</key><false/>
  <key>LSApplicationCategoryType</key><string>public.app-category.graphics-design</string>
</dict>
</plist>
PLIST

cp -f "$BIN" "$STAGING/Contents/MacOS/mvsplat-studio"
chmod +x "$STAGING/Contents/MacOS/mvsplat-studio"
printf '%s\n' "$ROOT" > "$STAGING/Contents/Resources/project_root.txt"
cp -f "$ROOT/assets/Sweetsplat.icns" "$STAGING/Contents/Resources/Sweetsplat.icns"

if command -v codesign >/dev/null 2>&1; then
  # Inside-out ad-hoc signing (`--deep` is deprecated): binary, then bundle.
  codesign --force --sign - "$STAGING/Contents/MacOS/mvsplat-studio" \
    && codesign --force --sign - "$STAGING" \
    || echo "warning: ad-hoc codesign failed" >&2
fi

rm -rf "$APP"
mv "$STAGING" "$APP"
trap - EXIT

echo "==> Done: open \"$APP\""
