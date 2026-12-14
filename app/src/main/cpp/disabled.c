// The upstream Snapdragon distribution links these registration entry points.
// Omit both optional backends, so neither a GPU driver nor an RPC service is needed.
// ggml's registry explicitly skips NULL entries.
#if defined(DISABLE_CL)
void *ggml_backend_opencl_reg(void) { return 0; }
#else
void *ggml_backend_rpc_reg(void) { return 0; }
#endif
