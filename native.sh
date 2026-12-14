#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
: "${ANDROID_NDK_ROOT:?Set ANDROID_NDK_ROOT to the extracted Android NDK r28c}"
OUT="$PWD/build/lib/arm64-v8a"
LLAMA="${LLAMA_DIR:-$PWD/build/llama-b13267}"
if [ ! -f "$LLAMA/include/llama.h" ]; then
  mkdir -p build
  curl --retry 3 -fLSs https://github.com/ggml-org/llama.cpp/releases/download/b13267/llama-b13267-bin-android-arm64-snapdragon.tar.gz -o build/runtime.tar.gz
  echo 'fef8c4b43caa2e1dd3d1ccc6fec13d733ef607ee2130a9e400e088f0469253eb  build/runtime.tar.gz' | sha256sum -c -
  tar xzf build/runtime.tar.gz -C build
fi
BIN="$ANDROID_NDK_ROOT/toolchains/llvm/prebuilt/linux-x86_64/bin"
mkdir -p "$OUT"
for lib in llama ggml ggml-base ggml-cpu ggml-hexagon ggml-htp-v75; do
  cp "$LLAMA/lib/lib$lib.so" "$OUT/"
done
for lib in llama ggml ggml-base ggml-cpu ggml-hexagon; do
  "$BIN/llvm-strip" --strip-debug "$OUT/lib$lib.so"
done
SRC=app/src/main/cpp
common=(-fPIC -O3 -shared -Wl,-z,max-page-size=16384 -Wl,--no-undefined -Wl,-z,relro,-z,now -s)
"$BIN/aarch64-linux-android34-clang" "${common[@]}" -DDISABLE_CL -Wl,-soname,libggml-opencl.so "$SRC/disabled.c" -o "$OUT/libggml-opencl.so"
"$BIN/aarch64-linux-android34-clang" "${common[@]}" -Wl,-soname,libggml-rpc.so "$SRC/disabled.c" -o "$OUT/libggml-rpc.so"
"$BIN/aarch64-linux-android34-clang++" "${common[@]}" -std=c++17 -static-libstdc++ -fvisibility=hidden -Wno-deprecated-declarations -Wl,-soname,libfoldlight.so -I"$LLAMA/include" "$SRC/engine.cpp" -L"$OUT" -lllama -lggml -lggml-base -o "$OUT/libfoldlight.so"
