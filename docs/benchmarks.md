# Measuring Qwen4 in Foldlight

## What the tests showed

On a Linux CPU, **Full cut peak engine RAM by 64%** and produced exactly the same 128-token reply as 1.0. It took longer to generate. **Less RAM** had the lowest peak. **Fast** had the highest rate and made a different tradeoff in accuracy. The tests used the actual 27.86 GB Qwen4-35B-A3B Q2_K download with all three checksums verified.

| Version and mode | Peak engine RAM | Tokens/s | First token after loading |
| --- | ---: | ---: | ---: |
| 1.0 | 9.96 GiB | 6.56 | 1.80 s |
| 1.1 Full | 3.62 GiB | 5.13 | 4.07 s |
| 1.1 Less RAM | 2.80 GiB | 3.88 | 5.45 s |
| 1.1 Fast | 3.25 GiB | 8.10 | 3.74 s |

These are single runs on an x86-64 Linux host with four CPU threads, a 16 GiB memory limit and the 4.39 GB third shard on a RAM-backed filesystem. The other two shards were on disk. The 1.1 test engine was told it had 4,800 MiB above the low-memory threshold. The resulting expert cache limits were 1,092 MiB for Full, 78 MiB of temporary space for Less RAM and 1,716 MiB for Fast. Fast used its existing dense cache. Another run of that Fast configuration reached 9.64 tokens/s. Storage and system load affect the result.

**The Flip6 NPU has not been benchmarked here.** A phone can have different memory usage, available cache, storage speed and thermal limits. The 1.0 baseline completed on the host. The phone’s original exit reason remains unknown. This test cannot establish a crash-free guarantee or a 20 tokens/s rate on the Flip6.

![During matching replies, resident RAM approaches 10 GiB in 1.0 and stays near 3.5 GiB in 1.1 Full](memory.svg)

The graph uses [resident memory samples](host-memory.csv) taken about every 100 ms during generation. The x-axis follows the number of output bytes emitted. The table uses the highest observed process high-water mark (VmHWM) including setup. Neither measure counts the full cost of the host’s RAM-backed storage or all OS caches.

All runs used the same question, a fixed seed and a 128-token limit. The two matching replies had SHA-256 `b3bb1a5e33042fc58d282cb13f31928abbe54ceb9bada09f8d170f1028d1e5c5`. Smaller prompt batches can change output even with all eight experts. Fast uses four experts and lower precision. No general accuracy score was measured.

A separate Full run generated 256 tokens and answered a follow-up about the same subject, reusing 319 prompt tokens. Its peak was 3.64 GiB. A simulated memory warning released the cache and still produced the same 32-token response as the baseline. A critical warning stopped with an error and preserved partial output. Buffered reads also passed the 32-token comparison.

## On the phone

Use **Device → Test NPU** with Qwen4 selected. This runs up to 64 generated tokens with a fixed question about rainbows. Check that the app confirms a matrix operation on **HTP0** during both prompt and reply processing. If only prompt processing was confirmed, the displayed rate cannot establish that reply decoding used Hexagon. **Test CPU** is a useful control.

For each mode, compare more than one run at a similar battery level and temperature. Record the mode, engine, generated tokens, tokens per second, time to first token and peak engine RAM. The first Fast run builds its cache. Loading and setup are excluded from the token rate. A one-token answer has no measurable decode interval.

Peak RAM is the engine process's resident high-water mark reported by the OS since the engine started. It includes mapped pages the system can reclaim. It excludes the UI process and may omit memory managed by the DSP driver or file cache. Expert reads count the requested compressed bytes during decoding, before block alignment, even if the filesystem satisfies them from cache. The cache limit covers the expert bank, including shared scratch space. It is not a limit on the whole process.

## Reproduce the Linux CPU check

Follow the build instructions in the root README. Run the host test once to install the Linux b13267 libraries, or set FOLDLIGHT_LLAMA_LIBS to their absolute directory. Provide the same three verified Q2_K shards listed in ModelStore.java. The host CLI uses a fixed sampler seed (1234) for comparisons. Android uses random sampling. Host results depend heavily on storage, model placement, CPU kernels and OS caching.

~~~sh
export FOLDLIGHT_QWEN4=/path/to/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf
./tests/engine.sh
python3 tests/bench.py full --tokens 128
python3 tests/bench.py fast --tokens 128 --profile fast
python3 tests/bench.py less --tokens 128 --profile less
# Optional 1.0 baseline. Use a machine that can tolerate a high memory load.
./tests/reference.sh
python3 tests/bench.py old --exe build/test/reference --tokens 128
~~~

Fast writes a temporary file and an app-format cache next to the shards. Use a writable folder with at least 2.3 GB free. The benchmark writes output text, runtime logs, sampled memory and JSON results to build/bench. Use a full git checkout for the baseline. The reference script reads the 1.0 source from git and changes only host library discovery, the fixed sampler seed and the token cap.

For optional Android UI testing on the host, use the same exported first-shard path. The tests use Robolectric, a simulated service binding and the actual host JNI engine.

~~~sh
FOLDLIGHT_RUN_35B=1 ./tests/host.sh
# After building the cache with the Fast benchmark above
FOLDLIGHT_RUN_35B=1 FOLDLIGHT_RUN_FAST=1 ./tests/host.sh
~~~

The Fast UI test uses a temporary hard link to exercise cache removal without copying another 1.27 GB. Put the cache and the test working directory on the same filesystem.

A completed run logs an EVENT 4 line. The first five fields are reply token count, decode rate, first-token seconds, omitted turns and a reply-limit flag. Version 1.1 appends peak resident MiB, reused tokens, expert bank MiB, expert requests, misses, requested read MiB, a direct-read flag and a cache-trim flag.

To exercise memory warnings in the **host** build, set FOLDLIGHT_PRESSURE_AT=3. The simulated low headroom causes eviction. With FOLDLIGHT_CRITICAL=1 as well the expected result is a controlled exit with code 2 and an EVENT 5 error. These are fault-injection tests. They cannot reproduce a Samsung process kill.
