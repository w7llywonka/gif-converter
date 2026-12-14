#!/bin/bash
# Build the same inference loop for a host console test or headless Android test.
set -euo pipefail
cd "$(dirname "$0")/.."
L="${FOLDLIGHT_LLAMA_LIBS:-$PWD/build/test/llama-b13267}"
python3 tools/llama.py host
src=build/llama.cpp-b13267
cpp=app/src/main/cpp
out=build/test/engine
flags=()
mkdir -p build/test
if [[ ${1:-} == jni ]]; then
  out=build/test/libfoldlight.so
  flags=(-DFOLDLIGHT_HOST_JNI -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -shared)
fi
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra -Wno-deprecated-declarations -pthread -fPIC -fvisibility=hidden \
    "${flags[@]}" -I"$src/src" -I"$src/include" -I"$src/ggml/include" \
    "$cpp"/{engine,foldstream,compact}.cpp build/core-host/core.a -L"$L" -Wl,-rpath,"$L" \
    -Wl,--gc-sections,--no-undefined -lggml -lggml-base -o "$out"
