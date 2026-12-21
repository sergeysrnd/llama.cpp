#pragma once

#include "common-context.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <cstdlib>
#include <cstring>

// Select once per process. Changing dispatch after CUDA graph capture is unsupported.
enum class rtx3090_op { topk, mmvf, mmq };

static inline bool rtx3090_enabled(int device, rtx3090_op op) {
    static const int mask = [] {
        const char * v = std::getenv("GGML_CUDA_RTX3090");
        if (!v) { return 0; }
        if (std::strcmp(v, "1") == 0)    { return 7; }
        if (std::strcmp(v, "topk") == 0) { return 1; }
        if (std::strcmp(v, "mmvf") == 0) { return 2; }
        if (std::strcmp(v, "mmq") == 0)  { return 4; }
        return 0;
    }();
    if (!(mask & (1 << static_cast<int>(op)))) {
        return false;
    }
    const auto & gpu = ggml_cuda_info().devices[device];
    return gpu.cc == GGML_CUDA_CC_AMPERE_GA10X && gpu.nsm == 82 && gpu.warp_size == 32;
}

// One message per specialization, including during graph capture. This counts dispatches, not executions.
template<int id>
static inline void rtx3090_trace(const char * name) {
    static const bool logged = [name] {
        if (std::getenv("GGML_CUDA_RTX3090_TRACE")) {
            std::fprintf(stderr, "ggml_cuda_rtx3090: dispatch %s\n", name);
        }
        return true;
    }();
    (void) logged;
}
#endif
