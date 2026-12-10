#!/usr/bin/env bash
# Build the browser viewer: compile simfire-wasm and copy it next to web/index.html.
# Serve with:  python -m http.server -d web 8000   (then open http://localhost:8000)
set -euo pipefail
cd "$(dirname "$0")/.."
command -v cargo >/dev/null 2>&1 || PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"
cargo build --release -p simfire-wasm --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/simfire_wasm.wasm web/simfire.wasm
if command -v wasm-opt >/dev/null 2>&1; then
    wasm-opt -O3 web/simfire.wasm -o web/simfire.wasm
fi
echo "web/simfire.wasm: $(wc -c < web/simfire.wasm | tr -d ' ') bytes"
