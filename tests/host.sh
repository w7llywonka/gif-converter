#!/bin/bash
# Optional headless UI + JNI test on Linux x86-64. Uses the real 1.7B model.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"
export PATH="$JAVA_HOME/bin:$PATH"
export ANDROID_JAR="${ANDROID_JAR:-${ANDROID_SDK_ROOT:-}/platforms/android-35/android.jar}"
LLAMA="${LLAMA_DIR:-$ROOT/build/llama-b13267}"
test -e "$LLAMA/include/llama.h" || ./native.sh
mkdir -p build/test
cd build/test
export HOME="$PWD" TMPDIR="$PWD/tmp"
mkdir -p tmp jars sdk classes
python3 "$ROOT/tests/deps.py"
export FOLDLIGHT_LLAMA_LIBS="$PWD/llama-b13267"
if [ ! -e "$FOLDLIGHT_LLAMA_LIBS/libllama.so" ]; then
    curl --retry 3 -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13267/llama-b13267-bin-ubuntu-x64.tar.gz -o host.tgz
    echo "a90ce9079e39e85fda069ed8241b199837eccc8d5f6462f3a6ad73376cc55440  host.tgz" | sha256sum -c -
    tar xf host.tgz
fi
export MODEL="${MODEL:-$PWD/Qwen_Qwen3-1.7B-Q4_0.gguf}"
if [ ! -e "$MODEL" ]; then
    curl --retry 3 -fsSL https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF/resolve/dcb19155b962dbb6389f4691a982043a8e651022/Qwen_Qwen3-1.7B-Q4_0.gguf -o "$MODEL"
fi
echo "c470091d31c4ada174ee5c2547daa020e930593cbca5ca8ca385ce8ff59a2fdf  $MODEL" | sha256sum -c -
g++ -std=c++17 -O2 -Wall -Wno-deprecated-declarations -DFOLDLIGHT_HOST_JNI -shared -fPIC \
   -I"$JAVA_HOME/include" -I"$JAVA_HOME/include/linux" -I"$LLAMA/include" \
   "$ROOT/app/src/main/cpp/engine.cpp" -L"$FOLDLIGHT_LLAMA_LIBS" -Wl,-rpath,"$FOLDLIGHT_LLAMA_LIBS" \
   -lllama -lggml -lggml-base -o libfoldlight.so
javac -proc:none -encoding UTF-8 -cp "jars/*:$ANDROID_JAR" -d classes $(find "$ROOT/app/src/main/java" -name '*.java') "$ROOT/tests/Integration.java"
java -Djava.library.path="$PWD" -Djava.io.tmpdir="$TMPDIR" -Duser.home="$HOME" -Djava.awt.headless=true \
   -Dfile.encoding=UTF-8 -Drobolectric.offline=true -Drobolectric.dependency.dir="$PWD/sdk" \
   -cp "classes:jars/*:$ANDROID_JAR" org.junit.runner.JUnitCore app.foldlight.Integration
