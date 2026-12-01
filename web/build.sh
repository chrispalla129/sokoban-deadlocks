#!/usr/bin/env bash
# Builds the static site into web/site: the wasm, the page and the level files. Serve it with any static
# server, e.g. python3 -m http.server -d web/site 8000
set -euo pipefail
cd "$(dirname "$0")"
cargo build --release --target wasm32-unknown-unknown
rm -rf site
mkdir -p site/levels
cp www/* target/wasm32-unknown-unknown/release/web.wasm site/
for f in ../data/v2/test/boxes*.txt; do cp "$f" "site/levels/test_$(basename "$f")"; done
cp ../scaling_study/levels/*.txt site/levels/
(cd site/levels && ls test_*.txt && ls | grep -v '^test_') > site/sets.txt
