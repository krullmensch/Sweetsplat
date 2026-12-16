#!/usr/bin/env bash
# Build the Sweetsplat desktop app for Linux:
#   1. web UI (npm run build)
#   2. native shell + Brush/Vulkan trainer (cargo build --release -p mvsplat-studio)
#   3. optional GPU probe
#
# --standalone builds a self-contained portable bundle in dist-app/Sweetsplat/:
# it embeds a relocatable Python runtime with CPU-only PyTorch and all locked
# backend dependencies, the built web UI and the demo images, needs no checkout
# or uv at runtime, and packages Sweetsplat-<version>-linux-<arch>.tar.gz.
#
# Usage: scripts/build-linux.sh [--skip-web] [--skip-cargo] [--skip-probe] [--standalone]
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
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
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
  timeout "$PROBE_TIMEOUT_S" "$BIN" probe \
    || echo "warning: GPU probe failed or timed out; native training will be unavailable" >&2
fi

if [[ $standalone -eq 0 ]]; then
  echo "==> Done: \"$BIN\""
  exit 0
fi

VERSION="$(grep -m1 '^version' "$BRUSH/studio/Cargo.toml" | sed -E 's/.*"(.*)".*/\1/')"
ARCH="$(uname -m)"
APP="$ROOT/dist-app/Sweetsplat"
STAGING="$APP.staging"
mkdir -p "$ROOT/dist-app"

REQS=""
FILTERED_REQS=""
cleanup() {
  rm -rf "$STAGING"
  [[ -n "$REQS" ]] && rm -f "$REQS"
  [[ -n "$FILTERED_REQS" ]] && rm -f "$FILTERED_REQS"
}
trap cleanup EXIT

echo "==> Assembling $APP"
rm -rf "$STAGING"
mkdir -p "$STAGING"

# Self-contained project root at <bundle>/app (discovered as sibling of mvsplat-studio).
echo "==> Embedding Python $PY_VERSION and backend dependencies (CPU-only PyTorch)"
[[ -f "$ROOT/web/dist/index.html" ]] || { echo "missing web/dist (run without --skip-web)" >&2; exit 1; }
APPDIR="$STAGING/app"
PYDIR="$APPDIR/.venv"
mkdir -p "$APPDIR/src" "$APPDIR/web" "$APPDIR/examples"

uv python install "$PY_VERSION" >/dev/null
BASE_PY="$(uv python find --managed-python "$PY_VERSION")"
BASE_PREFIX="$("$BASE_PY" -c 'import sys; print(sys.base_prefix)')"
cp -a "$BASE_PREFIX" "$PYDIR"
PY="$PYDIR/bin/python$PY_VERSION"
[[ -e "$PYDIR/bin/python" ]] || ln -s "python$PY_VERSION" "$PYDIR/bin/python"

REQS="$(mktemp)"
FILTERED_REQS="$(mktemp)"
(cd "$ROOT" && uv export --frozen --no-dev --no-emit-project --no-hashes --quiet -o "$REQS")

# Extract locked torch version and strip torch + Linux CUDA/NVIDIA/Triton deps
# (~5 GB on PyPI) so we install CPU-only torch from the PyTorch CPU index.
TORCH_VER="$("$PY" - "$REQS" "$FILTERED_REQS" <<'PYEOF'
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
torch_ver = None
kept = []
drop_re = re.compile(r"^(torch|triton|cuda[-_].*|nvidia[-_].*)$", re.IGNORECASE)

with open(src, "r", encoding="utf-8") as f:
    for raw in f:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        spec = line.split(";", 1)[0].strip()
        m = re.match(r"^([A-Za-z0-9_.-]+)\s*(?:\[[^\]]*\])?\s*==\s*([^\s;]+)", spec)
        if not m:
            kept.append(line)
            continue
        name, ver = m.group(1), m.group(2)
        if name.lower() == "torch":
            torch_ver = ver
            continue
        if drop_re.match(name):
            continue
        kept.append(line)

if not torch_ver:
    sys.stderr.write("error: could not find locked torch version in uv export\n")
    sys.exit(1)

with open(dst, "w", encoding="utf-8") as f:
    f.write("\n".join(kept) + "\n")

print(torch_ver)
PYEOF
)"

echo "==> Installing locked non-CUDA dependencies + CPU torch==$TORCH_VER"
uv pip install --quiet --python "$PY" --break-system-packages -r "$FILTERED_REQS"
uv pip install --quiet --python "$PY" --break-system-packages \
  --index-url https://download.pytorch.org/whl/cpu \
  --no-deps "torch==$TORCH_VER"

SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

# Verify zero CUDA/NVIDIA/Triton distributions were installed.
"$PY" - "$SITE" <<'PYEOF'
import importlib.metadata as md
import os
import sys

site = sys.argv[1]
bad_entries = sorted(
    entry
    for entry in os.listdir(site)
    if entry.lower().startswith(("nvidia", "cuda", "triton"))
)
bad_dists = sorted(
    dist.metadata["Name"]
    for dist in md.distributions(path=[site])
    if (dist.metadata["Name"] or "").lower().startswith(("nvidia", "cuda", "triton"))
)
if bad_entries or bad_dists:
    sys.stderr.write(
        f"error: unexpected CUDA/NVIDIA/Triton packages in site-packages: "
        f"entries={bad_entries}, dists={bad_dists}\n"
    )
    sys.exit(1)
PYEOF

# Compute relative path from site-packages to $APPDIR/src dynamically.
REL_SRC="$("$PY" -c 'import os, sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$APPDIR/src" "$SITE")"
printf '%s\n' "$REL_SRC" > "$SITE/sweetsplat.pth"

# uv records its install prefix in the build config; restore the neutral
# python-build-standalone value so no local path ships.
for f in "$PYDIR"/lib/python"$PY_VERSION"/_sysconfigdata_*.py; do
  [[ -f "$f" ]] || continue
  PREFIX_FROM="$BASE_PREFIX" perl -pi -e 's/\Q$ENV{PREFIX_FROM}\E/\/install/g' "$f"
done
rm -f "$PYDIR"/lib/python"$PY_VERSION"/__pycache__/_sysconfigdata_*.pyc

# Console scripts carry absolute shebangs into this build dir; the shell
# starts the backend as `python -m multiview_splat.cli`.
find "$PYDIR/bin" -mindepth 1 \( -type f -o -type l \) ! -name 'python*' -delete
rm -f "$PYDIR"/bin/python*-config
rm -rf "$PYDIR/lib/python$PY_VERSION/test" "$PYDIR/lib/python$PY_VERSION/idlelib" \
  "$PYDIR/lib/python$PY_VERSION/tkinter" "$PYDIR/lib/python$PY_VERSION/turtledemo" \
  "$PYDIR"/lib/tcl* "$PYDIR"/lib/tk* "$PYDIR"/lib/itcl* "$PYDIR/share"

cp -a "$ROOT/src/multiview_splat" "$APPDIR/src/multiview_splat"
cp -a "$ROOT/web/dist" "$APPDIR/web/dist"
cp -a "$ROOT/examples/fruits" "$APPDIR/examples/fruits"
cp -a "$ROOT/configs" "$APPDIR/configs"
cp -f "$ROOT/pyproject.toml" "$ROOT/LICENSE" "$APPDIR/"
: > "$APPDIR/.sweetsplat-bundled"
find "$APPDIR" -name __pycache__ -type d -prune -exec rm -rf {} +

# Precompile so launches don't recompile torch; record install paths, not
# this build dir, as source names.
"$PY" -m compileall -q -j 0 -s "$APPDIR" -p "/opt/sweetsplat/app" \
  "$APPDIR/src" "$SITE" >/dev/null

cp -f "$BIN" "$STAGING/mvsplat-studio"
chmod +x "$STAGING/mvsplat-studio"

# Panic locations embed $HOME/.cargo/... paths; blank the path with the exact
# same byte length so the ELF binary layout is unchanged.
if [[ -n "${HOME:-}" && "$HOME" == /* && "$HOME" != "/" ]]; then
  if [[ "$HOME" == /home/* ]]; then
    user_part="${HOME#/home/}"
    blank="$(printf '%*s' "${#user_part}" '' | tr ' ' x)"
    home_to="/home/$blank/"
  else
    rest="${HOME#/}"
    blank="$(printf '%*s' "${#rest}" '' | tr ' ' x)"
    home_to="/$blank/"
  fi
  HOME_FROM="$HOME/" HOME_TO="$home_to" perl -0777 -pi -e 's/\Q$ENV{HOME_FROM}\E/$ENV{HOME_TO}/g' \
    "$STAGING/mvsplat-studio"
fi

rm -rf "$APP"
mv "$STAGING" "$APP"
rm -f "$REQS" "$FILTERED_REQS"
trap - EXIT

TARBALL="$ROOT/dist-app/Sweetsplat-${VERSION}-linux-${ARCH}.tar.gz"
echo "==> Packaging $TARBALL"
rm -f "$TARBALL"
tar -czf "$TARBALL" -C "$ROOT/dist-app" Sweetsplat
du -sh "$APP" "$TARBALL"

echo "==> Done: \"$APP/mvsplat-studio\""
