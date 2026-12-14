// Optional, app-private dense Q4_0/Q8_0 cache. The original GGUFs stay
// immutable. Streamed experts (Q2_K and Q4_K), embeddings and routing remain
// at their original precision. Nothing here is an exported model format.
#include "compact.h"
#include "llama-model-loader.h"
#include "llama-mmap.h"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <future>
#include <stdexcept>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#include <vector>

using namespace std;

namespace {
thread_local CompactLoad *request = nullptr;
using Weight = llama_model_loader::llama_tensor_weight;
constexpr size_t block = 262144;
constexpr size_t page = 16384;
constexpr size_t packed_size = 1268858880ULL; // pinned model, 16 KiB tensor alignment
struct Header {
    uint64_t magic, schema, stamp, size;
};
struct RowSet {
    Weight *w;
    ggml_type type;
    size_t offset;
};
struct Task {
    ggml_type from, to;
    size_t count, src, dst;
};
struct File {
    int fd;
    ~File() { if (fd >= 0) close(fd); }
};
bool transfer(int fd, void *buf, size_t bytes, size_t offset, bool write) {
    auto *p = static_cast<char *>(buf);
    for (size_t i=0; i<bytes; ) {
        ssize_t r = write ? pwrite(fd, p+i, bytes-i, offset+i) : pread(fd, p+i, bytes-i, offset+i);
        if (r<0 && errno==EINTR) continue;
        if (r<=0) return false;
        i+=size_t(r);
    }
    return true;
}

vector<RowSet> layout(llama_model_loader &ml, size_t &bytes) {
    vector<RowSet> rows;
    for (auto &entry : ml.weights_map) {
        const auto &name = entry.first;
        auto &w = entry.second;
        const auto *t = w.tensor;
        if (w.idx != 2 || ggml_n_dims(t)!=2 || t->ne[0]%32 || ggml_nbytes(t)<1024*1024 ||
            name=="token_embd.weight") continue;
        if (t->type == GGML_TYPE_Q8_0 && name.find("hc_")==string::npos && name.find("ple_")==string::npos)
            rows.push_back({&w, GGML_TYPE_Q4_0, 0});
        if (t->type == GGML_TYPE_BF16) rows.push_back({&w, GGML_TYPE_Q8_0, 0});
    }
    sort(rows.begin(), rows.end(), [](auto &a, auto &b) { return a.w->offs < b.w->offs; });
    bytes=page;
    for (auto &r : rows) {
        r.offset=bytes;
        bytes += ggml_row_size(r.type, ggml_nelements(r.w->tensor));
        bytes = (bytes+page-1) & ~(page-1);
    }
    if (bytes != packed_size)
        throw runtime_error("Unknown Qwen4 layout. Use Full mode.");
    return rows;
}

void convert(int src, int dst, const vector<RowSet> &rows, CompactLoad &req) {
    vector<Task> tasks;
    for (auto &r : rows) {
        const auto *t = r.w->tensor;
        const size_t ne = ggml_nelements(t);
        for (size_t start=0; start<ne; start+=block) {
            tasks.push_back({t->type, r.type, min(block,ne-start),
                r.w->offs+ggml_row_size(t->type,start), r.offset+ggml_row_size(r.type,start)});
        }
    }
    atomic<size_t> next{0};
    atomic<bool> failed{false};
    auto work = [&](bool report) {
        vector<uint8_t> buf(2*block);
        vector<float> values(block);
        int previous = -1;
        while (!failed) {
            size_t i = next++;
            if (i>=tasks.size()) break;
            const Task &t = tasks[i];
            if (!transfer(src, buf.data(), ggml_row_size(t.from,t.count), t.src, false)) {
                failed=true;
                return;
            }
            if (t.from == GGML_TYPE_BF16)
                ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(buf.data()),values.data(),t.count);
            else
                ggml_get_type_traits(t.from)->to_float(buf.data(), values.data(), t.count);
            ggml_get_type_traits(t.to)->from_float_ref(values.data(), buf.data(), t.count);
            if (!transfer(dst, buf.data(), ggml_row_size(t.to,t.count), t.dst, true)) {
                failed=true;
                return;
            }
            if (report && previous != int(i*100/tasks.size())) {
                previous = int(i*100/tasks.size());
                req.progress(previous);
            }
        }
    };
    vector<future<void>> pool;
    try {
        for (int i=0;i<3;++i) pool.push_back(async(launch::async, work, false));
        work(true);
        for (auto &t : pool) t.get();
    } catch (...) { failed=true; throw; }
    if (failed) throw runtime_error("Storage error while preparing Fast mode. Try Full.");
}

void prepare(llama_model_loader &ml, CompactLoad &req) {
    if (ml.files.size()!=3 || ml.files[2]->size()!=4393913760ULL || ml.get_arch()!=LLM_ARCH_QWEN4EXP)
        throw runtime_error("Fast mode needs the catalog Qwen4 model.");
    const string file = ml.files[2]->path();
    const string folder = file.substr(0, file.find_last_of('/')+1);
    const string name = folder+"dense-v1.bin", temp = name+".part";
    const int source = ml.files[2]->file_id();
    size_t size;
    auto rows = layout(ml,size);
    struct stat origin{}, cache{};
    if (fstat(source,&origin)!=0) throw runtime_error("Unable to read Qwen4 metadata.");
    // A single immutable catalog revision. A new download invalidates the
    // derivative even if it has the same file size.
    Header header{0x464f4c444c495431ULL, 1, uint64_t(origin.st_ino) ^ (uint64_t(origin.st_mtime)<<32), size};
    Header actual{};
    File old{open(name.c_str(), O_RDONLY|O_NOFOLLOW|O_CLOEXEC)};
    const bool ready = old.fd>=0 && fstat(old.fd,&cache)==0 && uint64_t(cache.st_size)==size &&
            transfer(old.fd,&actual,sizeof(actual),0,false) && !memcmp(&actual,&header,sizeof(header));
    if (!ready) {
        // An interrupted build cannot be mistaken for a complete cache.
        File out{open(temp.c_str(), O_RDWR|O_CREAT|O_TRUNC|O_NOFOLLOW|O_CLOEXEC,0600)};
        if (out.fd<0) throw runtime_error("Cannot create Fast cache. Use Full mode.");
        try {
            struct statvfs space{};
            if (fstatvfs(out.fd,&space)==0 && uint64_t(space.f_bavail)*space.f_frsize<size+1000000000ULL)
                throw runtime_error("Fast needs 2.3 GB free to prepare. Full uses no extra storage.");
            if (ftruncate(out.fd,size)!=0) throw runtime_error("Unable to reserve the Fast cache.");
            convert(source,out.fd,rows,req);
            if (!transfer(out.fd,&header,sizeof(header),0,true) || fsync(out.fd)!=0 ||
                rename(temp.c_str(),name.c_str())!=0) throw runtime_error("Unable to save the Fast cache.");
        } catch (...) { unlink(temp.c_str()); throw; }
    }
    const uint16_t idx = uint16_t(ml.files.size());
    ml.files.emplace_back(new llama_file(name.c_str(),"rb"));
    for (auto &r : rows) {
        auto *t = r.w->tensor;
        r.w->idx = idx;
        r.w->offs = r.offset;
        t->type = r.type;
        t->nb[0] = ggml_type_size(t->type);
        t->nb[1] = ggml_row_size(t->type,t->ne[0]);
        t->nb[2] = t->nb[1]*t->ne[1];
        t->nb[3] = t->nb[2]*t->ne[2];
    }
}
} // namespace

CompactLoad::CompactLoad(bool enable, function<void(int)> callback) : enabled(enable), progress(std::move(callback)) {
    request=this;
}
CompactLoad::~CompactLoad() { request=nullptr; }
void attach_compact_weights(llama_model_loader &ml) {
    if (request && request->enabled) {
        try { prepare(ml,*request); }
        catch (const exception &e) { request->error=e.what(); throw; }
    }
}
