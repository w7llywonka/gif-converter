#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>

struct llama_model;
struct ggml_context;
struct ggml_tensor;
struct FoldStream;

struct StreamStats {
    uint64_t requests, reads, bytes, cache_mib;
    bool direct, failed;
};

void install_stream(llama_model & model, int cache_per_layer, int batch, int active, bool direct);
void check_stream(const llama_model & model);
void reset_stream(llama_model & model);
StreamStats stream_stats(const llama_model & model);
void stream_router(FoldStream & stream, ggml_context * ctx, int layer,
                   ggml_tensor *& ids, ggml_tensor *& weights, int64_t & selected,
                   ggml_tensor *& up, ggml_tensor *& gate, ggml_tensor *& down);
void trim_stream(llama_model &model);
