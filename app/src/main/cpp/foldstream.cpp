// Qwen4-35B-A3B Q2_K. Reuse one CPU expert bank across 40 *sequential*
// transformer layers. The graph reads the original router scores, then a CPU
// custom op loads just the selected rows and substitutes their bank indices.
// No model file is modified. The ggml kernels still see ordinary quantized data.
#include "foldstream.h"
#include "llama-model.h"
#include "ggml-cpp.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

using namespace std;

namespace {
constexpr int layers = 40, experts = 256, parts = 3, max_threads = 8;
constexpr size_t align_io = 16384;
constexpr size_t largest = 589824; // one Q4_K down projection
constexpr int max_keep = 40;

struct Region {
    void *ptr = MAP_FAILED;
    size_t size = 0;
    void allocate(size_t n) {
        size = n;
        ptr = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) throw runtime_error("No space for the expert cache.");
    }
    ~Region() { if (ptr != MAP_FAILED) munmap(ptr, size); }
};

struct Source {
    int fd = -1, direct = -1;
    uintptr_t base = 0;
    size_t length = 0;
    atomic<bool> bypass{false};

    void open_file(const llama_model::mapping &m, bool use_direct) {
        base = reinterpret_cast<uintptr_t>(m.addr);
        length = m.size;
        fd = open(m.path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw runtime_error("Could not reopen a model shard.");
        // Avoid read-ahead of adjacent, unselected experts on buffered reads.
        posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
#ifdef O_DIRECT
        if (use_direct) direct = open(m.path.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECT);
#endif
        bypass = direct >= 0;
    }
    ~Source() {
        if (direct >= 0) close(direct);
        if (fd >= 0) close(fd);
    }
    bool contains(const ggml_tensor *t) const {
        const auto p = reinterpret_cast<uintptr_t>(t->data);
        return p >= base && p - base < length && ggml_nbytes(t) <= length - (p - base);
    }
    bool read_at(size_t offset, void *dst, size_t bytes, char *tmp) {
        if (bypass.load(memory_order_relaxed)) {
            // Neither GGUF shard starts its tensors at a disk block boundary.
            // Read into a per-worker aligned block, including the leading bytes.
            const size_t gap = offset % align_io;
            ssize_t n;
            do {
                n = pread(direct, tmp, (gap + bytes + align_io - 1) & ~(align_io - 1), offset - gap);
            } while (n < 0 && errno == EINTR);
            if (n >= ssize_t(gap + bytes)) {
                memcpy(dst, tmp + gap, bytes);
                return true;
            }
            // Encrypted storage, some kernels and some filesystems reject
            // direct reads even when open(O_DIRECT) succeeds.
            bypass.store(false, memory_order_relaxed);
        }
        for (size_t done = 0; done < bytes; ) {
            ssize_t n = pread(fd, static_cast<char *>(dst) + done, bytes - done, offset + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += size_t(n);
        }
        return true;
    }
};

struct Slice {
    Source *source = nullptr;
    size_t offset = 0;
};
struct Layer {
    FoldStream *stream = nullptr;
    int index = 0;
    array<Slice, parts> slices;
    array<int, max_keep> occupants;
    array<float, experts> score{};
};
struct Read {
    int id, slot;
};
struct Projection {
    ggml_tensor *tensor = nullptr;
    Region bank;
    ggml_backend_buffer_ptr buffer;
    size_t stride = 0;
    char *at(int slot) const { return static_cast<char *>(bank.ptr) + slot * stride; }
    void init(ggml_context *ctx, const ggml_tensor *src, int slots) {
        stride = src->nb[2];
        tensor = ggml_new_tensor_3d(ctx, src->type, src->ne[0], src->ne[1], slots);
        if (tensor->nb[2] != stride || stride > largest || stride % align_io)
            throw runtime_error("Unsupported expert row size.");
        ggml_set_name(tensor, src->name);
        bank.allocate(stride * slots);
        buffer.reset(ggml_backend_cpu_buffer_from_ptr(bank.ptr, bank.size));
        if (!buffer || ggml_backend_tensor_alloc(buffer.get(), tensor, bank.ptr) != GGML_STATUS_SUCCESS)
            throw runtime_error("Could not allocate an expert projection.");
        ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
};

void advise_tensor(const ggml_tensor *t, int advice) {
    if (!t || !t->data || !t->buffer || !ggml_backend_buffer_is_host(t->buffer)) return;
    const size_t page = size_t(sysconf(_SC_PAGESIZE));
    const auto ptr = reinterpret_cast<uintptr_t>(t->data);
    const auto begin = (ptr + page - 1) & ~(page - 1);
    const auto end = (ptr + ggml_nbytes(t)) & ~(page - 1);
    if (begin < end) madvise(reinterpret_cast<void *>(begin), end - begin, advice);
}
} // namespace

struct FoldStream {
    int keep, active, transient;
    bool trimmed = false;
    ggml_context_ptr ctx;
    array<Projection, parts> proj;
    array<Layer, layers> layer;
    array<Source, 3> sources;
    array<Region, max_threads> staging;
    array<Read, experts> misses;
    int pending = 0;
    uint64_t requests = 0, reads = 0, bytes = 0;
    atomic<bool> failed{false};
    mutex lock;
    int arrivals = 0;

    FoldStream(llama_model &model, int cache_per_layer, int batch, int k, bool direct)
            : keep(cache_per_layer), active(k), transient(min(experts, batch*k)) {
        const auto maps = model.get_mappings();
        if (model.arch != LLM_ARCH_QWEN4EXP || model.layers.size() != layers ||
            (maps.size() != sources.size() && maps.size() != sources.size()+1) || keep < 0 || keep > max_keep ||
            batch < 1 || batch > 64 || (k != 8 && k != 4 && k != 2))
            throw runtime_error("Expected the catalog Qwen4 35B shards.");
        for (size_t i=0; i<sources.size(); ++i) sources[i].open_file(maps[i], direct);
        ctx.reset(ggml_init({size_t(8) * ggml_tensor_overhead(), nullptr, true}));
        if (!ctx) throw runtime_error("Could not initialize the streaming cache.");
        for (int il=0; il<layers; ++il) {
            Layer &l = layer[il];
            l.stream = this;
            l.index = il;
            l.occupants.fill(-1);
            const auto &block = model.layers[il];
            const ggml_tensor *t[parts] = {block.ffn_up_exps, block.ffn_gate_exps, block.ffn_down_exps};
            for (int p=0; p<parts; ++p) {
                auto w = t[p];
                if (!w || w->ne[0] != (p==2 ? 512 : 2048) || w->ne[1] != (p==2 ? 2048 : 512)
                    || w->ne[2] != experts || w->ne[3] != 1 || !ggml_is_contiguous(w)
                    || w->type != (p==2 ? GGML_TYPE_Q4_K : GGML_TYPE_Q2_K))
                    throw runtime_error("Unexpected Qwen4 expert layout.");
                if (!il) proj[p].init(ctx.get(), w, keep*layers + transient);
                for (auto &src : sources) if (src.contains(w)) {
                    l.slices[p] = {&src, reinterpret_cast<uintptr_t>(w->data)-src.base};
                    break;
                }
                if (!l.slices[p].source) throw runtime_error("An expert is outside the mapped shards.");
            }
        }
        if (direct) for (auto &s : staging) s.allocate(largest + 2*align_io);
        // The input tables are random gathers. Only the rows indexed by this
        // conversation need to stay mapped, even over multiple chat turns.
        advise_tensor(model.tok_embd, MADV_RANDOM);
        advise_tensor(model.per_layer_tok_embd, MADV_RANDOM);
    }

    // Reserve every hit before assigning misses. No slot still referenced by
    // this microbatch may be evicted. A decayed frequency score retains hot
    // experts, and one shared scratch range absorbs large prompt batches.
    bool prepare(Layer &l, ggml_tensor *dst, const ggml_tensor *ids) {
        pending = 0;
        const int n = int(ids->ne[0]*ids->ne[1]);
        if (failed || ids->type != GGML_TYPE_I32 || ids->ne[0] != active ||
            ids->ne[2] != 1 || ids->ne[3] != 1 || n > 512 || !ggml_is_contiguous(dst)) return false;
        array<int, experts> slots, count{};
        array<int, experts> wanted;
        int unique = 0;
        slots.fill(-1);
        auto *out = static_cast<int32_t *>(dst->data);
        for (int i=0; i<n; ++i) {
            int32_t id;
            memcpy(&id, static_cast<const char *>(ids->data)
                + (i/active)*ids->nb[1] + (i%active)*ids->nb[0], sizeof(id));
            if (id < 0 || id >= experts) return false;
            if (!count[id]++) wanted[unique++] = id;
            out[i] = id;
        }
        for (int i=0; i<experts; ++i) l.score[i] = l.score[i]*0.93f + count[i];
        const int base = l.index*keep;
        for (int s=0; !trimmed && s<keep; ++s) {
            const int id = l.occupants[s];
            if (id >= 0 && count[id]) slots[id] = base+s;
        }
        sort(wanted.begin(), wanted.begin()+unique,
             [&](int a, int b) { return l.score[a] > l.score[b]; });
        int scratch = 0;
        for (int i=0; i<unique; ++i) {
            const int id = wanted[i];
            if (slots[id] >= 0) continue;
            int victim = -1;
            float lowest = l.score[id];
            for (int s=0; !trimmed && s<keep; ++s) {
                int prev = l.occupants[s];
                if (prev < 0) { victim = s; break; }
                if (!count[prev] && l.score[prev] < lowest) {
                    victim = s;
                    lowest = l.score[prev];
                }
            }
            if (victim >= 0) {
                l.occupants[victim] = id;
                slots[id] = base + victim;
            } else {
                if (scratch >= transient) return false;
                slots[id] = keep*layers + scratch++;
            }
            misses[pending++] = {id, slots[id]};
        }
        for (int i=0; i<n; ++i) out[i] = slots[out[i]];
        requests += n;
        reads += pending;
        for (const auto &p : proj) bytes += pending*p.stride;
        return true;
    }

    // ggml synchronizes its workers before starting the next operator. The
    // first arrival publishes the read plan under this lock. Every worker then
    // fills disjoint slices, and the graph barrier protects the matmuls.
    static void gather(ggml_tensor *dst, const ggml_tensor *ids, int ith, int nth, void *data) {
        auto &l = *static_cast<Layer *>(data);
        auto &s = *l.stream;
        {
            lock_guard<mutex> guard(s.lock);
            if (!s.arrivals && (nth > max_threads || !s.prepare(l, dst, ids))) {
                memset(dst->data, 0, ggml_nbytes(dst));
                s.failed = true;
            }
            s.arrivals = (s.arrivals+1) % nth;
        }
        if (s.failed) return;
        auto tmp = reinterpret_cast<uintptr_t>(s.staging[ith].ptr);
        auto *aligned = reinterpret_cast<char *>((tmp+align_io-1) & ~(align_io-1));
        for (int i=ith; i<s.pending*parts; i+=nth) {
            const auto r = s.misses[i / parts];
            const auto &slice = l.slices[i % parts];
            auto &p = s.proj[i % parts];
            if (!slice.source->read_at(slice.offset + r.id*p.stride, p.at(r.slot), p.stride, aligned)) {
                // Never throw across the ggml worker pool. Abort at the decode
                // boundary without sampling any token from a failed read.
                memset(p.at(r.slot), 0, p.stride);
                s.failed = true;
            }
        }
    }
};

void install_stream(llama_model &m, int keep, int batch, int active, bool direct) {
    m.stream = make_shared<FoldStream>(m, keep, batch, active, direct);
}

void stream_router(FoldStream &s, ggml_context *ctx, int il, ggml_tensor *&ids, ggml_tensor *&weights,
                   int64_t &selected, ggml_tensor *&up, ggml_tensor *&gate, ggml_tensor *&down) {
    if (il < 0 || il >= layers || selected != 8) throw runtime_error("Unsupported Qwen4 router.");
    if (selected != s.active) {
        // Optional approximate routing. Preserve the original top-eight
        // normalization so the retained experts do not get amplified.
        selected = s.active;
        ids = ggml_view_2d(ctx, ids, selected, ids->ne[1], ids->nb[1], 0);
        weights = ggml_view_3d(ctx, weights, 1, selected, weights->ne[2], weights->nb[1], weights->nb[2], 0);
    }
    ids = ggml_map_custom1(ctx, ids, FoldStream::gather, GGML_N_TASKS_MAX, &s.layer[il]);
    ggml_set_name(ids, "foldlight_expert_slots");
    up = s.proj[0].tensor;
    gate = s.proj[1].tensor;
    down = s.proj[2].tensor;
}

void check_stream(const llama_model &m) {
    if (m.stream && m.stream->failed) throw runtime_error("Expert read failed. Check the model files and storage.");
}

void reset_stream(llama_model &m) {
    if (!m.stream) return;
    auto &s = *m.stream;
    for (const auto &p : s.proj) {
        if (s.transient > s.active)
            madvise(p.at(layers*s.keep + s.active), (s.transient-s.active)*p.stride, MADV_DONTNEED);
    }
    for (auto *t : {m.tok_embd, m.per_layer_tok_embd}) {
        if (!t) continue;
        for (const auto &src : s.sources) if (src.contains(t)) advise_tensor(t, MADV_DONTNEED);
    }
    s.requests = s.reads = s.bytes = 0;
}

StreamStats stream_stats(const llama_model &m) {
    if (!m.stream) return {};
    const auto &s = *m.stream;
    size_t mem = 0;
    for (const auto &p : s.proj) mem += s.trimmed ? p.stride*s.transient : p.bank.size;
    return {s.requests, s.reads, s.bytes, mem >> 20, s.sources[1].bypass && s.sources[2].bypass, s.failed};
}

void trim_stream(llama_model &m) {
    if (!m.stream || m.stream->trimmed) return;
    auto &s = *m.stream;
    for (const auto &p : s.proj) madvise(p.bank.ptr, p.bank.size, MADV_DONTNEED);
    s.trimmed = true;
}
