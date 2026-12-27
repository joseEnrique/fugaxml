#!/usr/bin/env bash
# Builds the npm package into ./pkg (or the folder given): the WebAssembly
# module for browsers (pkg/web) and for Node.js (pkg/node), the entry points,
# the Web Worker and the type definitions.
#
# Needs the wasm32-unknown-unknown target (rustup target add wasm32-unknown-unknown)
# and wasm-bindgen-cli of the version in Cargo.lock:
#   cargo install wasm-bindgen-cli --version "$(./build.sh --bindgen-version)"
# With wasm-opt (binaryen) on the PATH the module is also shrunk.
set -euo pipefail
cd "$(dirname "$0")"
ROOT=../..
NEEDED=$(awk '/^name = "wasm-bindgen"$/ {getline; gsub(/[^0-9.]/, ""); print; exit}' "$ROOT/Cargo.lock")
if [ "${1:-}" = "--bindgen-version" ]; then echo "$NEEDED"; exit 0; fi
OUT=${1:-pkg}
HAVE=$(wasm-bindgen --version | awk '{print $2}')
[ "$HAVE" = "$NEEDED" ] || { echo "wasm-bindgen is $HAVE; this build needs $NEEDED" >&2; exit 1; }

cargo build -p fugaxml-wasm --target wasm32-unknown-unknown --release
WASM=$ROOT/target/wasm32-unknown-unknown/release/fugaxml_wasm.wasm
rm -rf "$OUT"
mkdir -p "$OUT"
wasm-bindgen --target web --out-dir "$OUT/web" "$WASM"
wasm-bindgen --target nodejs --out-dir "$OUT/node" "$WASM"
if command -v wasm-opt >/dev/null; then
    for module in "$OUT"/web/*_bg.wasm "$OUT"/node/*_bg.wasm; do wasm-opt -O3 "$module" -o "$module"; done
fi
# Symbol.dispose in the definitions needs TypeScript's "esnext.disposable" library; the method is still there without its type.
sed -i.bak '/\[Symbol\.dispose\]/d' "$OUT"/web/fugaxml_wasm.d.ts "$OUT"/node/fugaxml_wasm.d.ts && rm "$OUT"/*/*.bak
echo '{"type": "module"}' > "$OUT/web/package.json"         # the two builds are different kinds of module
echo '{"type": "commonjs"}' > "$OUT/node/package.json"
cp npm/* "$ROOT/LICENSE" "$OUT/"
VERSION=$(awk -F'"' '/^version = / {print $2; exit}' "$ROOT/Cargo.toml")
sed -i.bak "s/\"version\": \"0.0.0\"/\"version\": \"$VERSION\"/" "$OUT/package.json" && rm "$OUT/package.json.bak"
echo "built $OUT (fugaxml $VERSION): $(du -k "$OUT/web/fugaxml_wasm_bg.wasm" | cut -f1) KiB of WebAssembly"
