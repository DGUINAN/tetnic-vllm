#pragma once
#include "strata/kernels/ple.hpp"

namespace strata::kernels {

// qwen4exp single-token geometry: N=embd at run time (FlashNext 2560, Qwen4-35B-A3B 2048),
// streams=4, history=9, convolution kernel=4/dilation=3. All buffers are caller-owned and capture-safe.
struct NativePlePostopsBuffers {
    float* key;        // HD, normalized projected key
    float* query;      // HD, temporary normalized hidden; may equal normalized
    float* gate;       // 4
    float* gated;      // HD
    float* normalized; // HD, append this to history AFTER this function
    float* conv;       // HD
    float* result;     // HD, may equal hidden exactly
};

// Matches pinned llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d CUDA
// build_ple AFTER the two projections. Only norm_key/query/conv and conv1d_f16
// fields of weights are used. Gamma is full [1,4] x N; history is row-fastest
// [9,HD], and F16 taps are [4,HD]. Inputs must be finite.
// `N` = embedding width, `HD` = 4 * N. Require an explicit stream, nonnull
// aligned pointers and disjoint writable spans, with only the two exact
// aliases documented above allowed. No allocation or synchronization; retain
// every buffer through any captured graph execution.
void native_ple_postops(const float* projected_key, const float* hidden,
                        const float* value, const float* history,
                        const PleWeights& weights, const NativePlePostopsBuffers& buffers,
                        void* stream, int N = 2560, int HD = 4 * 2560);

/// The prompt path: T tokens at once, element for element the arithmetic of T calls of native_ple_postops with
/// the history advanced after each.  `key` (T x HD) holds the projected keys and is normalized in place;
/// `hidden` (T x HD) becomes the result; `value` T x N; `query_norm` (T x HD, the normalized hidden, then
/// the normalized gated values), `gated` (T x HD) and `gate` (T x 4) are scratch; `history` (9 rows per
/// channel) is advanced past the T tokens.
void native_ple_postops_batch(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                              float* query_norm, float* gated, float* gate, int T, void* stream,
                              int N = 2560, int HD = 4 * 2560);

/// The verify window: native_ple_postops_batch whose norms divide by the column count at run time, exactly as
/// native_gr_rms_norm_weighted (the per-token path's) does, so every value is bitwise that of T native_ple_postops
/// calls with the history advanced after each; it also writes `snap` (T x 9 x HD): the history after each token,
/// as the per-token path's copies leave it for the commit.
void native_ple_postops_batch_snap(float* key, float* hidden, const float* value, float* history, const PleWeights& w,
                                   float* query_norm, float* gated, float* gate, int T, float* snap, void* stream,
                                   int N = 2560, int HD = 4 * 2560);

} // namespace strata::kernels
