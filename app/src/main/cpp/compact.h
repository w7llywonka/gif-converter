#pragma once
#include <functional>
#include <string>
struct llama_model_loader;

// The loader runs synchronously. Scope this request to its calling thread so a
// model opened normally can never pick up the optional lower-precision copy.
struct CompactLoad {
    bool enabled;
    std::function<void(int)> progress;
    std::string error;
    CompactLoad(bool enable, std::function<void(int)> callback);
    ~CompactLoad();
    CompactLoad(const CompactLoad &) = delete;
    CompactLoad &operator=(const CompactLoad &) = delete;
};
void attach_compact_weights(llama_model_loader &loader);
