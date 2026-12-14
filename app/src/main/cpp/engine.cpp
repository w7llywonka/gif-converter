#include "llama.h"
#include "ggml-cpu.h"
#include "foldstream.h"
#include "compact.h"
#include <sys/resource.h>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
using Clock = chrono::steady_clock;
using Tokens = vector<llama_token>;
struct Sink {
    virtual void send(int kind, const string &payload) = 0;
    // MiB above Android's low memory threshold. -2 means severe thermal stress.
    virtual int headroom() { return 4800; }
    virtual ~Sink() = default;
};
enum Event { STATUS = 1, PIECE, VERIFIED, DONE, ERROR };
static int peak_mib() {
    rusage usage{};
    return getrusage(RUSAGE_SELF, &usage) == 0 ? int(usage.ru_maxrss / 1024) : 0;
}

struct Evidence {
    ggml_backend_buffer_type_t target = nullptr;
    bool confirmed = false;
};

// ggml asks before a node, then calls back after the selected graph slice
// has run and synchronized. A registry entry alone does not establish use.
static bool inspect(ggml_tensor *t, bool ask, void *data) {
    auto &proof = *static_cast<Evidence *>(data);
    if (ask) {
        return !proof.confirmed && t->buffer && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && !ggml_is_empty(t)
            && (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID)
            && ggml_backend_buffer_get_type(t->buffer) == proof.target;
    }
    proof.confirmed = true;
    return true;
}

struct Engine {
    Evidence proof;
    ggml_backend_dev_t devices[2] = {};
    llama_model_tensor_buft_override cpu_experts[2] = {};
    unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    Tokens prefix;
    bool npu, large, trimmed = false;
    int active, keep, profile;
    Clock::time_point checked{};
    void guard(Sink &sink, bool force = false) {
        if (!large || (!force && Clock::now()-checked < chrono::milliseconds(350))) return;
        checked = Clock::now();
        const int room = sink.headroom();
        if (room == -2) throw runtime_error("The phone is too warm. Let it cool down before retrying.");
        if (room < 640 && !trimmed && model) {
            trim_stream(*model);
            trimmed = true;
            batch = min(batch, 8);
            sink.send(STATUS, "Released the expert cache to save RAM");
        }
        if (room < 128)
            throw runtime_error("Stopped to protect the phone from low memory. Close other apps and retry.");
    }
    int window, batch;
    const llama_vocab *vocab;
    explicit Engine(const char *path, bool useHTP, bool q4, Sink &sink, int mode = 0)
        : npu(useHTP), large(q4), active(mode == 2 ? 4 : 8), keep(0), profile(mode),
          window(q4 ? 1024 : 3072), batch(q4 ? 32 : 128) {
        bool direct = true;
        if (large) {
            guard(sink, true);
            const int room = sink.headroom();
            // 40 slots (one per layer) cost 48.75 MiB. Leave room for dense
            // weights, the runtime, prompt scratch and Android.
            keep = profile == 2 ? clamp((room - 3000) / 50, 0, 32)
                                : clamp((room - 3700) / 50, 0, 16);
            if (room < 4000) batch = room < 3200 ? 8 : 16;
            if (profile == 1) { keep = 0; batch = 8; }
#if !defined(__ANDROID__) && !defined(FOLDLIGHT_HOST_JNI)
            if (getenv("FOLDLIGHT_KEEP")) keep = atoi(getenv("FOLDLIGHT_KEEP"));
            if (getenv("FOLDLIGHT_BATCH")) batch = clamp(atoi(getenv("FOLDLIGHT_BATCH")), 1, 64);
            direct = !getenv("FOLDLIGHT_BUFFERED");
#endif
        }
        sink.send(STATUS, npu ? "Opening Hexagon" : "Starting CPU");
#if defined(FOLDLIGHT_HOST_JNI)
        ggml_backend_load_all_from_path(getenv("FOLDLIGHT_LLAMA_LIBS"));
#endif
        // Never log prompts or the large per-node graph trace in normal use.
        llama_log_set([](ggml_log_level level, const char *message, void *) {
            if (level == GGML_LOG_LEVEL_ERROR) fputs(message, stderr);
        }, nullptr);
        llama_backend_init();
        devices[0] = npu ? ggml_backend_dev_by_name("HTP0") : nullptr;
        if (npu && !devices[0]) throw runtime_error("Android did not expose Hexagon HTP0. Try CPU in Device.");
        if (npu) proof.target = ggml_backend_dev_buffer_type(devices[0]);
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.no_host = true;
        // Fast mode also packs the large dense matrices. They fit in a
        // smaller accelerator allocation. Keep all routed experts on CPU.
        mp.n_gpu_layers = npu ? -1 : 0;
        if (q4 && npu) mp.n_gpu_layers = profile == 2 ? 41 : profile == 1 ? 4 : 8;
        cpu_experts[0] = {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()};
        if (large) {
            // The CPU router streams the experts. Supported dense weights can use HTP.
            mp.load_mode = LLAMA_LOAD_MODE_MMAP;
            mp.lazy_mode = LLAMA_LAZY_MODE_ON;
            mp.tensor_buft_overrides = cpu_experts;
            mp.use_extra_bufts = false;
        }
        sink.send(STATUS, large ? "Mapping Qwen4 shards" : "Loading weights");
        bool pack = large && profile == 2;
#if !defined(__ANDROID__) && !defined(FOLDLIGHT_HOST_JNI)
        if (getenv("FOLDLIGHT_NO_PACK")) pack = false;
        if (getenv("FOLDLIGHT_PACK")) pack = true;
#endif
        CompactLoad prepare(pack, [&](int pct) {
            guard(sink);
            sink.send(STATUS, "Preparing Fast mode  ·  " + to_string(pct) + "%");
        });
        model.reset(llama_model_load_from_file(path, mp));
        if (!prepare.error.empty()) throw runtime_error(prepare.error);
        if (!model) throw runtime_error("Could not load the model. Check available memory and the selected engine.");
        if (large) {
            install_stream(*model, keep, batch, active, direct);
            guard(sink, true);
            sink.send(STATUS, "Opened Qwen4  ·  " + to_string(stream_stats(*model).cache_mib) + " MiB expert cache limit");
        }
        vocab = llama_model_get_vocab(model.get());
        auto cp = llama_context_default_params();
        cp.n_ctx = window;
        cp.n_batch = cp.n_ubatch = batch;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.offload_kqv = npu && !large;
        cp.op_offload = npu && !large;
#if !defined(__ANDROID__) && !defined(FOLDLIGHT_HOST_JNI)
        if (getenv("FOLDLIGHT_THREADS"))
            cp.n_threads = cp.n_threads_batch = clamp(atoi(getenv("FOLDLIGHT_THREADS")), 1, 8);
#endif
        if (npu) {
            cp.cb_eval = inspect;
            cp.cb_eval_user_data = &proof;
        }
        ctx.reset(llama_init_from_model(model.get(), cp));
        if (!ctx) throw runtime_error("Could not allocate the context. Try a smaller model.");
    }

    Tokens tokenize(const string &s, bool special) const {
        Tokens out(s.size() + 32);
        int n = llama_tokenize(vocab, s.data(), s.size(), out.data(), out.size(), false, special);
        if (n < 0) throw runtime_error("Message could not be tokenized.");
        out.resize(n);
        return out;
    }
    // Trusted role markers and untrusted message text are tokenized separately.
    Tokens conversation(const vector<string> &turns, int limit, int &dropped) const {
        if (turns.empty() || turns.size()%2 == 0) throw runtime_error("Missing user message.");
        const string assistant = large ? "<|im_start|>assistant\n<think></think>"
                                       : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        const auto prefix = large ? tokenize("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n", true) : Tokens{};
        auto append = [](Tokens &a, const Tokens &b) { a.insert(a.end(), b.begin(), b.end()); };
        Tokens ids;
        dropped = 0;
        for (int i = int(turns.size()) - 1; i >= 0; i -= 2) {
            auto pair = tokenize("<|im_start|>user\n", true);
            append(pair, tokenize(turns[i], false));
            append(pair, tokenize("<|im_end|>\n" + (i+1 < int(turns.size()) && !large ?
                "<|im_start|>assistant\n" : assistant), true));
            if (i+1 < int(turns.size())) {
                append(pair, tokenize(turns[i+1], false));
                append(pair, tokenize("<|im_end|>\n", true));
            }
            if (prefix.size()+ids.size()+pair.size()+limit > size_t(window)) {
                if (ids.empty()) throw runtime_error("This message is too long for the context. Please shorten it.");
                dropped = i / 2 + 1;
                break;
            }
            ids.insert(ids.begin(), pair.begin(), pair.end());
        }
        ids.insert(ids.begin(), prefix.begin(), prefix.end());
        return ids;
    }
    void run(const vector<string> &turns, int limit, Sink &sink) {
        limit = clamp(limit, 1, large ? 256 : 768);
        int dropped;
        auto ids = conversation(turns, limit, dropped);
        // Never rewind recurrent state approximately. Reuse only a byte-for-byte
        // identical token prefix that has already been fully evaluated.
        size_t reused = prefix.size();
        if (!reused || reused >= ids.size() || !equal(prefix.begin(), prefix.end(), ids.begin())) {
            reused = 0;
            llama_memory_clear(llama_get_memory(ctx.get()), true);
        }
        prefix.clear();
        guard(sink, true);
        proof.confirmed = false;
        const auto start = Clock::now();
        for (size_t off = reused; off < ids.size(); ) {
            int n = min<int>(batch, ids.size()-off);
            sink.send(STATUS, "Reading prompt  ·  " + to_string(off + n) + " / " + to_string(ids.size()));
            if (llama_decode(ctx.get(), llama_batch_get_one(ids.data()+off, n)) != 0)
                throw runtime_error("Prompt evaluation failed. Try a smaller model or CPU.");
            off += n;
            check_stream(*model);
            guard(sink);
        }
        llama_synchronize(ctx.get());
        check_stream(*model);
        reset_stream(*model); // shed the extra scratch pages used by the prompt
        prefix = ids;
        if (npu && !proof.confirmed)
            throw runtime_error("No Hexagon matrix operation was confirmed. Try CPU or a smaller model.");
        sink.send(VERIFIED, npu ? "HTP0" : "CPU");
        // Check the generation phase independently from the prompt pass.
        proof.confirmed = false;
        auto chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
        unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(chain, llama_sampler_free);
        llama_sampler_chain_add(chain, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, 1.08f, 0, 0));
        llama_sampler_chain_add(chain, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(chain, llama_sampler_init_top_p(0.8f, 1));
        llama_sampler_chain_add(chain, llama_sampler_init_temp(0.65f));
#if !defined(__ANDROID__) && !defined(FOLDLIGHT_HOST_JNI)
        llama_sampler_chain_add(chain, llama_sampler_init_dist(1234));
#else
        llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
#endif
        auto first = Clock::now(), last = first, update = first;
        int count = 0;
        bool decode_verified = false;
        auto rate = [&] {
            double seconds = chrono::duration<double>(last-first).count();
            return count > 1 && seconds > 0 ? (count-1)/seconds : 0.;
        };
        while (count < limit) {
            auto id = llama_sampler_sample(chain, ctx.get(), -1);
            check_stream(*model);
            if (npu && proof.confirmed && !decode_verified) {
                sink.send(VERIFIED, "HTP0_DECODE");
                decode_verified = true;
            }
            if (llama_vocab_is_eog(vocab, id)) break;
            last = Clock::now();
            if (!count) first = last;
            char buf[4096];
            int n = llama_token_to_piece(vocab, id, buf, sizeof buf, 0, false);
            if (n < 0) throw runtime_error("Could not read a token.");
            if (n) sink.send(PIECE, string(buf, n));
            ++count;
            if (count > 1 && (count == 2 || last-update > chrono::milliseconds(700))) {
                char live[140];
                snprintf(live, sizeof live, "%d tokens  ·  %.2f tok/s  ·  %d MiB peak", count, rate(), peak_mib());
                sink.send(STATUS, live);
                update = last;
            }
            guard(sink);
            if (count < limit) {
                if (llama_decode(ctx.get(), llama_batch_get_one(&id, 1)) != 0)
                    throw runtime_error("Generation was interrupted by the runtime.");
                check_stream(*model);
                prefix.push_back(id);
            }
        }
        if (!count) throw runtime_error("The model returned an empty answer. Try rephrasing.");
        double prompt = chrono::duration<double>(first-start).count();
        const auto stats = stream_stats(*model);
        char info[220];
        snprintf(info, sizeof info, "%d %.2f %.2f %d %d %d %zu %llu %llu %llu %llu %d %d", count,
                 rate(), prompt, dropped, count == limit, peak_mib(), reused,
                 (unsigned long long)stats.cache_mib, (unsigned long long)stats.requests,
                 (unsigned long long)stats.reads, (unsigned long long)(stats.bytes>>20), stats.direct, trimmed);
        reset_stream(*model);
        sink.send(DONE, info);
    }
};

#if defined(__ANDROID__) || defined(FOLDLIGHT_HOST_JNI)
#include <jni.h>

struct AndroidSink : Sink {
    JNIEnv *env;
    jobject receiver;
    jmethodID method, budget;
    AndroidSink(JNIEnv *e, jobject obj) : env(e), receiver(obj) {
        budget = e->GetMethodID(e->GetObjectClass(obj), "headroomMiB", "()I");
        method = e->GetMethodID(e->GetObjectClass(obj), "event", "(I[B)V");
    }
    int headroom() override {
        int room = env->CallIntMethod(receiver, budget);
        if (env->ExceptionCheck()) throw runtime_error("Unable to check phone memory.");
        return room;
    }
    void send(int kind, const string &payload) override {
        jbyteArray b = env->NewByteArray(payload.size());
        if (!b) throw runtime_error("No memory for output.");
        env->SetByteArrayRegion(b, 0, payload.size(), reinterpret_cast<const jbyte *>(payload.data()));
        env->CallVoidMethod(receiver, method, kind, b);
        env->DeleteLocalRef(b);
        if (env->ExceptionCheck()) throw runtime_error("The app closed.");
    }
};

static string readBytes(JNIEnv *e, jbyteArray a) {
    string value(e->GetArrayLength(a), '\0');
    e->GetByteArrayRegion(a, 0, value.size(), reinterpret_cast<jbyte *>(value.data()));
    return value;
}

// One serialized caller in a dedicated service process. Reuse weights across
// turns. Replacing the selection releases the old context before loading.
static unique_ptr<Engine> engine;
static string current;
extern "C" JNIEXPORT void JNICALL Java_app_foldlight_InferenceService_generate(
        JNIEnv *e, jobject obj, jbyteArray filename, jboolean htp, jboolean q4, jobjectArray history, jint cap, jint profile) {
    AndroidSink sink(e, obj);
    try {
        string path = readBytes(e, filename);
        if (!engine || current != path || engine->large != bool(q4) || engine->npu != bool(htp) || engine->profile != profile) {
            engine.reset();
            current = path;
            engine = make_unique<Engine>(path.c_str(), htp, q4, sink, profile);
        }
        vector<string> turns;
        for (jsize i=0; i<e->GetArrayLength(history); ++i) {
            auto bytes = static_cast<jbyteArray>(e->GetObjectArrayElement(history, i));
            turns.push_back(readBytes(e, bytes));
            e->DeleteLocalRef(bytes);
        }
        engine->run(turns, cap, sink);
    } catch (const exception &ex) {
        engine.reset();
        if (!e->ExceptionCheck()) sink.send(ERROR, ex.what());
    }
}
#else
// Test the exact same tokenizer, prompt, sampler and decode loop on the host.
struct Console : Sink {
    string answer;
    int pieces = 0;
    int headroom() override {
        if (const char *at = getenv("FOLDLIGHT_PRESSURE_AT")) {
            if (pieces >= atoi(at)) return getenv("FOLDLIGHT_CRITICAL") ? 0 : 300;
        }
        return 4800;
    }
    void send(int kind, const string &s) override {
        if(kind == PIECE) { ++pieces; answer+=s; fwrite(s.data(), 1, s.size(), stdout);fflush(stdout);}
        else fprintf(stderr, "\nEVENT %d %s\n", kind, s.c_str());
    }
};
int main(int argc, char **argv) {
    if (argc < 5) return 1;
    if (const char *libs = getenv("FOLDLIGHT_LLAMA_LIBS")) ggml_backend_load_all_from_path(libs);
    else ggml_backend_load_all();
    Console sink;
    try {
        int profile = getenv("FOLDLIGHT_PROFILE") ? atoi(getenv("FOLDLIGHT_PROFILE")) : 0;
        int cap = getenv("FOLDLIGHT_CAP") ? atoi(getenv("FOLDLIGHT_CAP")) : 96;
        Engine e(argv[1], string(argv[2])=="htp", string(argv[3])=="large", sink, profile);
        if (getenv("FOLDLIGHT_PREPARE_ONLY")) return 0;
        vector<string> turns(argv+4, argv+argc);
        e.run(turns, cap, sink);
        if (const char *follow = getenv("FOLDLIGHT_FOLLOWUP")) {
            turns.push_back(sink.answer);
            turns.emplace_back(follow);
            sink.answer.clear();
            e.run(turns, cap, sink);
        }
        return 0;
    } catch(const exception &ex) {
        sink.send(ERROR, ex.what());
        return 2;
    }
}
#endif
