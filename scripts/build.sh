#!/usr/bin/env bash
# Configure and build the C++ replay engine + GoogleTest suite.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export PATH="$HOME/.local/bin:$PATH"

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
echo
echo "Binaries: build/edgequant_replay, build/edgequant_features, build/edgequant_tests"
