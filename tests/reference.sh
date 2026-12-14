#!/bin/bash
# Optional 1.0 baseline. Requires this git repository with the release history
# and the upstream b13267 Linux bundle, including its unmodified libllama.
set -euo pipefail
cd "$(dirname "$0")/.."
L="${FOLDLIGHT_LLAMA_LIBS:-$PWD/build/test/llama-b13267}"
src=build/llama.cpp-b13267
mkdir -p build/test
git show 2e8bc9aceb887bfff48c1a38c3ee263cef084798:app/src/main/cpp/engine.cpp |
  sed -e 's/llama_sampler_init_dist(LLAMA_DEFAULT_SEED)/llama_sampler_init_dist(1234)/' \
      -e 's/argv+argc), 96/argv+argc), getenv("FOLDLIGHT_CAP") ? atoi(getenv("FOLDLIGHT_CAP")) : 96/' \
      -e 's/ggml_backend_load_all();/ggml_backend_load_all_from_path(getenv("FOLDLIGHT_LLAMA_LIBS"));/' \
    > build/test/reference.cpp
g++ -std=c++17 -O3 -Wno-deprecated-declarations -I"$src/include" -I"$src/ggml/include" build/test/reference.cpp \
   -L"$L" -Wl,-rpath,"$L" -lllama -lggml -lggml-base -o build/test/reference
