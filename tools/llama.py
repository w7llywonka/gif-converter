#!/usr/bin/env python3
"""Build the two catalog architectures with a CPU expert stream inside the graph."""
import concurrent.futures
import hashlib
import os
import pathlib
import subprocess
import sys

Path = pathlib.Path
root = Path(__file__).resolve().parent.parent
os.chdir(root)
native = root / "app/src/main/cpp"
build = root / "build"
archive = build / "b13267.tgz"
tree = build / "llama.cpp-b13267"
src = tree / "src"
digest = "527e65059a250fa0249b828711ef286ea24d06e935cb9f8b84dc844af27c8c51"
version = "b13267"
platform = sys.argv[1]
assert platform in ("android", "host")
obj = build / ("core-" + platform)
obj.mkdir(exist_ok=True, parents=True)


def run(*args):
    subprocess.run(args, check=True)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for part in iter(lambda: file.read(1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def change(path, old, new):
    file = src / path
    contents = file.read_text()
    if contents.count(old) != 1:
        raise RuntimeError("Unexpected upstream source in " + path)
    file.write_text(contents.replace(old, new))


# Regenerate from the checked archive whenever the source transform changes.
stamp = tree / ".foldlight"
stamp_id = digest + sha(Path(__file__))
if not stamp.exists() or stamp.read_text() != stamp_id:
    if not archive.exists():
        run("curl", "--retry", "3", "-fsSL",
            "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/refs/tags/" + version,
            "-o", archive)
    if sha(archive) != digest:
        raise RuntimeError("Wrong SHA-256 for " + str(archive))
    base = tree.name + "/"
    run("tar", "xzf", archive, "-C", build, base+"src", base+"include", base+"ggml/include")
    (src/"llama-version.h").write_text('#pragma once\n#define LLAMA_VERSION "b13267"\n#define LLAMA_COMMIT "b13267-foldlight"\n')
    # Only include the two implementations used by ModelStore.
    path = src / "llama-model.cpp"
    text = path.read_text()
    first = text.index("        case LLM_ARCH_CLIP:", text.index("static llama_model * llama_model_mapping"))
    last = text.index("        default:", first)
    keep = ""
    for name in ("QWEN3", "QWEN4EXP"):
        start = text.index("        case LLM_ARCH_"+name+":", first, last)
        keep += text[start:text.index(";", start)+2]
    change("llama-model.cpp", text[first:last], keep)
    # On Qwen4, don't prefault the shards or submit a multi-gigabyte read-ahead.
    change("llama-model.cpp", "ml.init_mappings(true,", "ml.init_mappings(arch != LLM_ARCH_QWEN4EXP,")
    change("llama-mmap.cpp", "if (posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL))",
           "if (prefetch && posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL))")
    change("llama-model.h", "struct llama_model {",
           "struct FoldStream;\nstruct llama_model {\n    std::shared_ptr<FoldStream> stream;")
    change("llama.cpp", '#include "llama-version.h"', '#include "llama-version.h"\n#include "compact.h"')
    change("llama.cpp", "ml.lazy.mode = params.lazy_mode;",
           "ml.lazy.mode = params.lazy_mode;\n        attach_compact_weights(ml);")
    # A synchronous upload leaves a second, file-backed copy resident. Release
    # complete source pages immediately, even when the file also has CPU data.
    change("llama-model-loader.cpp", '#include "llama-model-loader.h"',
           '#include "llama-model-loader.h"\n#include <sys/mman.h>\n#include <unistd.h>')
    change("llama-model-loader.cpp", """                ggml_backend_tensor_set(cur, data, 0, n_size);
            }
        } else {
            const auto & file = files.at(weight->idx);""", """                ggml_backend_tensor_set(cur, data, 0, n_size);
                if (get_arch() == LLM_ARCH_QWEN4EXP && !check_tensors && n_size >= MiB) {
                    const uintptr_t mask = uintptr_t(sysconf(_SC_PAGESIZE))-1;
                    const uintptr_t lo = (uintptr_t(data)+mask)&~mask;
                    const uintptr_t hi = (uintptr_t(data)+n_size)&~mask;
                    if (lo < hi) madvise(reinterpret_cast<void *>(lo), hi-lo, MADV_DONTNEED);
                }
            }
        } else {
            const auto & file = files.at(weight->idx);""")
    # Keep the original router and normalization. The new CPU op has a data
    # dependency on its IDs and supplies cache indices for all three matmuls.
    change("llama-graph.cpp", '#include "llama-graph.h"', '#include "llama-graph.h"\n#include "foldstream.h"')
    change("llama-graph.cpp", "    //call early so that topk-moe can be used", """
    if (model.stream) {
        stream_router(*model.stream, ctx0, il, selected_experts, weights, n_expert_used,
                      up_exps, gate_exps, down_exps);
    }
    //call early so that topk-moe can be used""")
    change("llama-graph.cpp", "const uint32_t n_expert_used_il = hparams.n_expert_used(il);",
           "const uint32_t n_expert_used_il = model.stream ? n_expert_used : hparams.n_expert_used(il);")
    stamp.write_text(stamp_id)


flags = ["-std=c++17", "-O3", "-DNDEBUG", "-fPIC", "-fvisibility=hidden", "-ffunction-sections",
         "-fdata-sections", "-pthread", "-Wno-deprecated-declarations", "-DGGML_SHARED",
         "-I"+str(src), "-I"+str(tree/"include"), "-I"+str(tree/"ggml/include"), "-I"+str(native)]
if platform == "android":
    tools = Path(os.environ["ANDROID_NDK_ROOT"]) / "toolchains/llvm/prebuilt/linux-x86_64/bin"
    cxx = tools/"aarch64-linux-android34-clang++"
    ar = tools/"llvm-ar"
    flags += ["-march=armv8.2-a+dotprod+fp16"]
else:
    cxx = "g++"
    ar = "ar"
key = digest + sha(src / "llama-model.h") + str(cxx) + str(flags)
sources = sorted(src.glob("*.cpp")) + [src/"models/qwen3.cpp", src/"models/qwen4exp.cpp", src/"models/delta-net-base.cpp"]


def compile_one(file):
    out = obj / (file.stem + ".o")
    cache = obj / (file.stem + ".sha")
    signature = key + sha(file) + (sha(native / "foldstream.h") if file.name == "llama-graph.cpp" else "")
    if file.name == "llama.cpp":
        signature += sha(native / "compact.h")
    if not out.exists() or not cache.exists() or cache.read_text() != signature:
        print(platform, file.name, flush=True)
        run(cxx, *flags, "-c", file, "-o", out)
        cache.write_text(signature)
    return out


with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.getenv("JOBS", "3"))) as pool:
    objects = list(pool.map(compile_one, sources))
run(ar, "rcs", obj/"core.a", *objects)
