#include "llama.h"
#include "ggml-cpu.h"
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
    virtual ~Sink() = default;
};
enum Event { STATUS = 1, PIECE, VERIFIED, DONE, ERROR };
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
    bool npu, large;
    int window, batch;
    const llama_vocab *vocab;
    explicit Engine(const char *path, bool useHTP, bool q4, Sink &sink)
        : npu(useHTP), large(q4), window(q4 ? 1024 : 3072), batch(q4 ? 32 : 128) {
        sink.send(STATUS, npu ? "Opening Hexagon" : "Starting CPU");
#if defined(FOLDLIGHT_HOST_JNI)
        ggml_backend_load_all_from_path(getenv("FOLDLIGHT_LLAMA_LIBS"));
#endif
        llama_backend_init();
        devices[0] = npu ? ggml_backend_dev_by_name("HTP0") : nullptr;
        if (npu && !devices[0]) throw runtime_error("Android did not expose Hexagon HTP0. Try CPU in Device.");
        if (npu) proof.target = ggml_backend_dev_buffer_type(devices[0]);
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.no_host = true;
        mp.n_gpu_layers = npu ? (q4 ? 8 : -1) : 0;
        cpu_experts[0] = {"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()};
        if (large) {
            // Only the last eight dense blocks are candidates for HTP. Keep
            // the giant expert matrices file-backed, with lazy PLE gathers.
            mp.load_mode = LLAMA_LOAD_MODE_MMAP;
            mp.lazy_mode = LLAMA_LAZY_MODE_ON;
            mp.tensor_buft_overrides = cpu_experts;
            mp.use_extra_bufts = false;
        }
        sink.send(STATUS, large ? "Mapping Qwen4 shards" : "Loading weights");
        model.reset(llama_model_load_from_file(path, mp));
        if (!model) throw runtime_error("Could not load the model. Check available memory and the selected engine.");
        vocab = llama_model_get_vocab(model.get());
        auto cp = llama_context_default_params();
        cp.n_ctx = window;
        cp.n_batch = cp.n_ubatch = batch;
        cp.n_threads = cp.n_threads_batch = 4;
        cp.offload_kqv = npu && !large;
        cp.op_offload = npu && !large;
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
        sink.send(STATUS, "Reading " + to_string(ids.size()) + " tokens");
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        proof.confirmed = false;
        const auto start = Clock::now();
        for (size_t off = 0; off < ids.size(); off += batch) {
            int n = min<int>(batch, ids.size()-off);
            if (llama_decode(ctx.get(), llama_batch_get_one(ids.data()+off, n)) != 0)
                throw runtime_error("Prompt evaluation failed. Try a smaller model or CPU.");
        }
        llama_synchronize(ctx.get());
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
        llama_sampler_chain_add(chain, llama_sampler_init_dist(LLAMA_DEFAULT_SEED));
        auto first = Clock::now();
        int count = 0;
        while (count < limit) {
            auto id = llama_sampler_sample(chain, ctx.get(), -1);
            if (llama_vocab_is_eog(vocab, id)) break;
            if (!count) first = Clock::now();
            char buf[4096];
            int n = llama_token_to_piece(vocab, id, buf, sizeof buf, 0, false);
            if (n < 0) throw runtime_error("Could not read a token.");
            if (n) sink.send(PIECE, string(buf, n));
            if (++count < limit && llama_decode(ctx.get(), llama_batch_get_one(&id, 1)) != 0)
                throw runtime_error("Generation was interrupted by the runtime.");
        }
        if (npu && proof.confirmed) sink.send(VERIFIED, "HTP0_DECODE");
        if (!count) throw runtime_error("The model returned an empty answer. Try rephrasing.");
        double seconds = chrono::duration<double>(Clock::now()-first).count();
        double prompt = chrono::duration<double>(first-start).count();
        char info[200];
        snprintf(info, sizeof info, "%d %.2f %.2f %d %d", count, count > 1 && seconds > 0 ? (count-1)/seconds : 0.,
                 prompt, dropped, count == limit);
        sink.send(DONE, info);
    }
};

#if defined(__ANDROID__) || defined(FOLDLIGHT_HOST_JNI)
#include <jni.h>

struct AndroidSink : Sink {
    JNIEnv *env;
    jobject receiver;
    jmethodID method;
    AndroidSink(JNIEnv *e, jobject obj) : env(e), receiver(obj) {
        method = e->GetMethodID(e->GetObjectClass(obj), "event", "(I[B)V");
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
        JNIEnv *e, jobject obj, jbyteArray filename, jboolean htp, jboolean q4, jobjectArray history, jint cap) {
    AndroidSink sink(e, obj);
    try {
        string path = readBytes(e, filename);
        if (!engine || current != path || engine->large != bool(q4) || engine->npu != bool(htp)) {
            engine.reset();
            current = path;
            engine = make_unique<Engine>(path.c_str(), htp, q4, sink);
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
    void send(int kind, const string &s) override {
        if(kind == PIECE) {fwrite(s.data(), 1, s.size(), stdout);fflush(stdout);}
        else fprintf(stderr, "\nEVENT %d %s\n", kind, s.c_str());
    }
};
int main(int argc, char **argv) {
    if (argc < 5) return 1;
    ggml_backend_load_all();
    Console sink;
    try {
        Engine e(argv[1], string(argv[2])=="htp", string(argv[3])=="large", sink);
        e.run(vector<string>(argv+4, argv+argc), 96, sink);
        return 0;
    } catch(const exception &ex) {
        sink.send(ERROR, ex.what());
        return 2;
    }
}
#endif
