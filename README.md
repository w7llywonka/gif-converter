# Foldlight for Galaxy Z Flip6

Foldlight is a native, text-only Android chat app for the Snapdragon 8 Gen 3 in the Galaxy Z Flip6. It ships with a Hexagon v75 backend and a manually selectable CPU engine. It requires Android 14 or later. Treat the app as an experimental build until it has been tested on your particular phone and firmware.

**[Download Foldlight 1.1 for Android](https://raw.githubusercontent.com/w7llywonka/gif-converter/v1.1.0/downloads/Foldlight.apk)** · [Release notes](https://github.com/w7llywonka/gif-converter/releases/tag/v1.1.0) · [Qwen4 test results](docs/benchmarks.md)

**Updating from 1.0?** Install the APK over the existing app to keep your models. Pick Qwen4 in Models and try **Device → Less RAM → Test NPU** if the previous version stopped after a few words.

<img src="docs/models.png" width="286" alt="Foldlight model catalog"> <img src="docs/qwen4.png" width="286" alt="Qwen4 controls in the Device screen">

*Android UI test captures. The device screen shows a simulated test environment.*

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

### Running Qwen4 on the Flip6

Version 1.1 has the same application ID and signing certificate as 1.0. Uninstalling or clearing the app’s data deletes downloaded models.

1. Select **Qwen4 35B-A3B** in **Models** and go to **Device**.
2. Choose **Full** for the original weights or **Less RAM** if the previous version stopped after a few words.
3. Tap **Hexagon NPU → Test NPU**. The test requests up to 64 reply tokens. The first run can spend considerably longer reading the prompt than generating each word. Tap **Stop** at any time to release the inference process.
4. Check the HTP0 confirmation, token count, speed, first-token time and **Last run** details. If you see a native error or an unconfirmed exit, test the same mode with **CPU** to isolate a possible driver issue. A memory warning can interrupt a reply. You can copy a partial reply, edit your request or retry.
5. Try **Fast** if you have spare storage and can tolerate lower accuracy. Compare the same test and check the answer quality in chat.

| Device mode | Expert weights | Tradeoff |
| --- | --- | --- |
| Full | All 8 per token and layer, adaptive cache | Keeps the downloaded weights at their original precision. |
| Less RAM | All 8, smaller prompt batches, no retained experts | Reads more from storage and reduces the Hexagon allocation. |
| Fast | 4 of 8, adaptive cache | Experimental. Also reduces precision on selected dense matrices. May change answers or reduce accuracy. |

Fast builds a 1.27 GB local cache on first use. Keep 2.3 GB free for setup. **Clear Fast cache** removes only that copy. Full and Less RAM use the existing three GGUF files without a conversion or extra download.

The [article](https://memeburn.com/galaxy-z-fold-8-npu-qwen4/) describes a custom Hexagon v81 implementation on a Fold8. Foldlight uses a public Q2_K quantization of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and targets the Flip6’s v75. **20 tokens per second on the Flip6 has not been demonstrated.** Storage throughput, model precision, device temperature, available RAM and driver support all affect speed. The 35B model remains experimental.

### What changed in 1.1

- Qwen4 loads without requesting whole-shard read-ahead. The 11.52 GB lookup table is gathered by row. The model still uses a large virtual address range. Mapping a file and having every page resident in RAM are different.
- After each layer selects experts, CPU workers read only the required quantized projections into a bounded bank. Frequently reused experts have dedicated slots. A shared range serves misses and is trimmed after prompt evaluation. Supported devices use aligned direct reads with a buffered fallback. The routed experts stay on CPU. Dense operations can run on Hexagon.
- The engine checks Android's available memory and thermal state during large-model generation. It can release the expert cache and reduce the next prompt batch. It stops at critical pressure. Android can still end a process between checks. When the engine disappears the UI checks Android's process exit history before attributing it to low memory.
- The prompt cache skips previous work only when the prior evaluated tokens exactly match the beginning of a new turn. A fresh or truncated conversation resets the model state.

### Data and performance

- The only requested Android permission is Internet access. Model files come directly from Hugging Face and its download infrastructure over HTTPS. File revisions, sizes, and SHA-256 checksums are in ModelStore.java.
- Model files and settings stay in app-private storage. Messages are held in memory for the open session. Closing the session, Android process reclamation, or switching models can clear them. Uninstalling removes downloaded models.
- NPU mode explicitly selects HTP0. Some work runs on CPU, including sampling and unsupported operations. The verification callback observes a synchronized, nonempty matrix operation using the selected HTP device buffer. It checks prompt processing and reply decoding separately. This runtime check does not measure hardware utilization or the percentage of work offloaded.
- The rate is the number of intervals between emitted tokens divided by elapsed time from the first to the last. First-token time includes prompt processing but excludes loading. The session-local speed comparison keeps the latest Device test for each mode and engine when at least 16 tokens were generated. Hexagon entries require verified reply decoding. The engine unloads after one minute of inactivity.
- The prompt includes up to eight prior question/answer pairs that fit. Context is 3,072 tokens for Qwen3 and 1,024 for Qwen4, including the reserved reply length. Qwen4 has a 256-token reply cap. Both use their non-thinking templates.
- NPU availability depends on Samsung firmware exposing the vendor FastRPC library and allowing Hexagon sessions. The packaged app does not require root.

## Verification and limits

[Benchmark results and instructions](docs/benchmarks.md) cover actual Qwen4 inference, peak process memory, the original 1.0 comparison, and host test limitations. The three Qwen4 shards passed SHA-256 checks. Headless Android tests exercised the real JNI code, local CPU chat, switching modes, follow-up questions and unavailable-HTP handling. Download tests cover pause, resume, corrupted files, invalid ranges, redirects and timeouts. The APK was checked for signing identity, ZIP alignment, native dependencies and manifest settings.

A physical Flip6 was unavailable. Installation on Samsung firmware, NPU execution, device speed, battery use and the 4B model still need on-device checks.

## Build from source

Use a Linux x86-64 machine with Bash, Python 3.9+, JDK 17, curl, tar, zip, sha256sum, Android platform 35, Build Tools 35.0.0 and NDK r28c. The standalone build uses official Android tools directly. With a standard Android SDK installation, run the following commands from this folder, adjusting the two paths.

```sh
export JAVA_HOME=/path/to/jdk-17
export ANDROID_SDK_ROOT=/path/to/Android/Sdk
export FOLDLIGHT_PASSWORD="$(openssl rand -hex 24)"
./build.sh
```

Keep the password and generated `build/local.p12` private if you need to sign future updates to your build. Reuse the same password for later builds. A fresh key produces a distinct signing identity. Rebuilding from source with another key cannot update the supplied APK in place. The private key for the supplied APK is excluded.

The script produces `build/Foldlight.apk`. It downloads the [b13267 Snapdragon package](https://github.com/ggml-org/llama.cpp/releases/tag/b13267) and checks its SHA-256 before use. The build also downloads the matching upstream source archive, verifies it, and compiles the two catalog architectures into libfoldlight.so. The exact changes for mapping, expert routing and the optional compact cache are in tools/llama.py and app/src/main/cpp. To reuse a verified extraction, set LLAMA_DIR to the absolute directory containing lib and include. The script accepts ANDROID_NDK_ROOT, BUILD_TOOLS and ANDROID_JAR as overrides. See [upstream Snapdragon documentation](https://github.com/ggml-org/llama.cpp/blob/b13267/docs/backend/snapdragon/README.md).

The GPU and remote RPC registration entry points in disabled.c return null, which ggml skips. This avoids the vendor OpenCL dependency and removes the unused remote backend. The unmodified Hexagon backend is separate. The app requests libcdsprpc.so as optional and sets the DSP library search path in a private engine service. The Hexagon backend and DSP binary come from the upstream release.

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

The host integration test also needs g++, Python 3 and unzip. It retrieves the Linux runtime, the model, Robolectric and test dependencies. To use an existing 1.7B file, set MODEL to its absolute path. The test uses a Linux JNI build of engine.cpp, a simulated Android service binding and the app’s real views. It writes captures under build/test. See [the benchmark guide](docs/benchmarks.md) to run Qwen4 through the host CLI and optional Android UI tests.

## Package identity

- APK SHA-256 `35a4f3f690fcf91eddc4c6801a054de44200d6223eaf02554f26ea63d653119b`
- Signing certificate SHA-256 `c39c946d4c7e40ba7c02e5720d1c7c0a5fba0486be436cf3d5bf9eba379d3cc5`
- Third-party notices are in app/src/main/assets/licenses.txt and under third_party. Qwen weights are downloaded separately.
