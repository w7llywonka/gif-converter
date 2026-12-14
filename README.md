# Foldlight for Galaxy Z Flip6

Foldlight is a native, text-only Android chat app for the Snapdragon 8 Gen 3 in the Galaxy Z Flip6. It ships with a Hexagon v75 backend and a manually selectable CPU engine. It requires Android 14 or later. Treat the app as an experimental build until it has been tested on your particular phone and firmware.

**[Download Foldlight 1.0 for Android](https://raw.githubusercontent.com/w7llywonka/gif-converter/aa7235341655340a17a767ce398b388695c589d9/downloads/Foldlight.apk)** · [Release notes](https://github.com/w7llywonka/gif-converter/releases/tag/v1.0.0)

<img src="docs/models.png" width="295" alt="Foldlight model downloads and storage requirements">

## First run

1. Open the signed Foldlight APK on the Flip6 and follow Android’s installation prompt. The application ID is `app.foldlight`.
2. On **Models**, choose **Qwen3 1.7B** and confirm the 1.23 GB download. Use Wi-Fi if possible. The app can resume partial downloads. Keep it open until verification finishes.
3. Go to **Device → Hexagon NPU → Test NPU**. A short prompt runs the selected model. A successful test displays **HTP0 matrix operation confirmed** and indicates which phases were observed. The header shows your selected engine. Look at the test result to verify execution.
4. Open **Chat**. After the model has been saved, chat works offline. Try it in airplane mode. The stop button releases the inference process. Select response text to copy it.
5. If the driver refuses the request, try the 470 MB model. If the problem persists, select **Device → CPU → Test CPU**. The app never silently retries an NPU request on CPU. You can remove downloaded files on the Models screen.

### Available models

| Download | Size | Configuration |
| --- | ---: | --- |
| [Qwen3 0.6B](https://huggingface.co/bartowski/Qwen_Qwen3-0.6B-GGUF) | 470 MB | Q4_0, small test |
| [Qwen3 1.7B](https://huggingface.co/bartowski/Qwen_Qwen3-1.7B-GGUF) | 1.23 GB | Q4_0, recommended first |
| [Qwen3 4B](https://huggingface.co/bartowski/Qwen_Qwen3-4B-GGUF) | 2.38 GB | Q4_0, higher memory demand |
| [Qwen4 35B-A3B](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) | 27.86 GB | Q2_K, experimental, three shards |

Sizes are decimal. Downloads require an additional 1 GB of free space. The app only loads its catalog of pinned, checksum-verified GGUF files. No account, API key, or other server is needed for chat.

### About Qwen4

The [Memeburn article](https://memeburn.com/galaxy-z-fold-8-npu-qwen4/) describes an unpublished, chip-specific engine for Hexagon v81. Its reported memory and throughput figures have not been reproduced here. Foldlight targets Hexagon v75. The Qwen4 entry uses a publicly available, compressed version of the [same base model](https://huggingface.co/Qwen/Qwen4-35B-A3B). It uses llama.cpp to memory-map model files, read the large PLE lookup table on demand, and keep the routed expert matrices on the CPU. The last eight transformer blocks are candidates for NPU acceleration of supported operations. Disk-backed data still uses RAM as it is read.

**This model may be too slow to use or fail to run on a 12 GB phone.** Android can terminate the engine under memory pressure. Test the smaller models first. If Qwen4 stalls, tap Stop. If the phone becomes hot, let it cool down. The app blocks starting a request when Android reports severe thermal stress.

### Data and performance

- The only requested Android permission is Internet access. Model files come directly from Hugging Face and its download infrastructure over HTTPS. File revisions, sizes, and SHA-256 checksums are in ModelStore.java.
- Model files and settings stay in app-private storage. Messages are held in memory for the open session. Closing the session, Android process reclamation, or switching models can clear them. Uninstalling removes downloaded models.
- NPU mode explicitly selects HTP0. Some work runs on CPU, including sampling and unsupported operations. The verification callback observes a synchronized, nonempty matrix operation using the selected HTP device buffer. It checks prompt processing and reply decoding separately. This runtime check does not measure hardware utilization or the percentage of work offloaded.
- The rate measures generated tokens after the first token. First-token time includes prompt processing but excludes loading. Very short replies are poor benchmarks. The engine unloads after one minute of inactivity.
- The prompt includes up to eight prior question/answer pairs that fit. Context is 3,072 tokens for Qwen3 and 1,024 for Qwen4, including the reserved reply length. Qwen4 has a 256-token reply cap. Both use their non-thinking templates.
- NPU availability depends on Samsung firmware exposing the vendor FastRPC library and allowing Hexagon sessions. The packaged app does not require root.

## Verification and limits

The supplied Android APK passed signature verification, ZIP alignment and manifest inspection. The arm64 package contains the JNI engine, llama.cpp libraries and Hexagon v75 DSP library. The same JNI inference code was exercised on a Linux CPU with the Android UI in Robolectric, including a multi-turn chat with the 1.7B model. The host test also verified that an unavailable HTP0 produces an explicit error. The 0.6B model ran in a host CPU smoke test. Downloader tests covered pause, resume, corrupt files, invalid ranges, redirects and timeouts. The live 1.7B download passed SHA-256 verification. The first Qwen4 shard passed a live resume and checksum test, and all three shards’ real headers passed a metadata-only loader check.

No physical Galaxy Z Flip6 was connected. Android installation, vendor driver access, NPU performance, battery use, Qwen3 4B inference and full Qwen4 inference remain unverified. Host CPU timings do not predict phone performance.

## Build from source

Use a Linux x86-64 machine with Bash, JDK 17, curl, tar, zip, sha256sum, Android platform 35, Build Tools 35.0.0 and NDK r28c. The standalone build uses official Android tools directly. With a standard Android SDK installation, run the following commands from this folder, adjusting the two paths.

```sh
export JAVA_HOME=/path/to/jdk-17
export ANDROID_SDK_ROOT=/path/to/Android/Sdk
export FOLDLIGHT_PASSWORD="$(openssl rand -hex 24)"
./build.sh
```

Keep the password and generated `build/local.p12` private if you need to sign future updates to your build. Reuse the same password for later builds. A fresh key produces a distinct signing identity. Rebuilding from source with another key cannot update the supplied APK in place. The private key for the supplied APK is excluded.

The script produces `build/Foldlight.apk`. It downloads the [b13267 Snapdragon package](https://github.com/ggml-org/llama.cpp/releases/tag/b13267) and checks its SHA-256 before use. To reuse a verified extraction, set LLAMA_DIR to the absolute directory containing lib and include. The script accepts ANDROID_NDK_ROOT, BUILD_TOOLS and ANDROID_JAR as overrides. See [upstream Snapdragon documentation](https://github.com/ggml-org/llama.cpp/blob/b13267/docs/backend/snapdragon/README.md).

The GPU and remote RPC registration entry points in disabled.c return null, which ggml skips. This avoids the vendor OpenCL dependency and removes the unused remote backend. The unmodified Hexagon backend is separate. The app requests libcdsprpc.so as optional and sets the DSP library search path in a private engine service. The engine uses the C API directly.

## Repeatable checks

```sh
export PATH="$JAVA_HOME/bin:$PATH"
mkdir -p build/tests
javac --release 11 -d build/tests app/src/main/java/app/foldlight/ModelStore.java tests/ModelStoreTest.java
java -cp build/tests app.foldlight.ModelStoreTest
# Optional live test of the 11 MB first Qwen4 shard
java -cp build/tests app.foldlight.ModelStoreTest --live
# Optional CPU integration test with real Qwen3 1.7B and headless Android views
./tests/host.sh
```

The host integration test also needs g++, Python 3 and unzip. It retrieves the Linux runtime, the model, Robolectric and test dependencies. To use an existing 1.7B file, set MODEL to its absolute path. The test uses a Linux JNI build of engine.cpp, a simulated Android service binding and the app’s real views. It writes captures under build/test.

## Package identity

- APK SHA-256 `412d20460bcd04468fd178204dcfe6a3c8bb84cca92c9123542f2659c85c58bf`
- Signing certificate SHA-256 `c39c946d4c7e40ba7c02e5720d1c7c0a5fba0486be436cf3d5bf9eba379d3cc5`
- Third-party notices are in app/src/main/assets/licenses.txt and under third_party. Qwen weights are downloaded separately.
