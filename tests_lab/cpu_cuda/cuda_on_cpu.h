// Runs a CUDA kernel on the CPU, thread for thread: every CUDA thread of a block is a fiber, __syncthreads and the warp
// operations are barriers between fibers. For finding mistakes in a kernel without a GPU (or without stopping the
// engine that uses it); it says nothing about speed. Shared memory starts as NaN, so a read before a write shows.
// Include this instead of <cuda_fp16.h>, then the kernel's header; give the namespace its shared memory with
// CPU_CUDA_SHARED; call cpu_cuda::run(grid, threads, [&] { kernel(...); }).
#pragma once
#include <ucontext.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#define __global__ static
#define __device__
#define __host__
#define __forceinline__ inline
#define __shared__
#define __restrict__
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(...)
#define CPU_CUDA_SHARED(bytes) alignas(16) unsigned char smem[bytes]

struct dim3 { unsigned x = 1, y = 1, z = 1; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct alignas(8) uint2 { uint32_t x, y; };
struct alignas(16) uint4 { uint32_t x, y, z, w; };
struct alignas(8) float2 { float x, y; };
using __half = _Float16;
struct alignas(4) __half2 { __half x, y; };
inline uint4 make_uint4(uint32_t a, uint32_t b, uint32_t c, uint32_t d) { return {a, b, c, d}; }
inline float2 make_float2(float a, float b) { return {a, b}; }
inline __half2 __floats2half2_rn(float a, float b) { return {(__half)a, (__half)b}; }
inline int64_t min(int64_t a, int64_t b) { return a < b ? a : b; }
inline int64_t max(int64_t a, int64_t b) { return a > b ? a : b; }
using std::exp2f;
using std::fmaxf;

namespace cpu_cuda {
struct Barrier { int arrived = 0; uint64_t round = 0; };
struct Fiber { ucontext_t ctx; dim3 tid; bool done; float lane[8]; uint32_t ops[4]; };
inline dim3 grid, block;
inline std::vector<std::unique_ptr<Fiber>> fibers;
inline std::vector<char> stacks;
inline ucontext_t host;
inline Fiber* self;
inline std::function<void()> body;
inline Barrier whole, warps[64];

inline void yield() { swapcontext(&self->ctx, &host); }
inline void wait(Barrier& b, int n) {
  const uint64_t mine = b.round;
  if (++b.arrived == n) { b.arrived = 0; ++b.round; return; }
  while (b.round == mine) yield();
}
inline void sync_warp() { wait(warps[self->tid.x / 32], 32); }
inline Fiber& lane_of(int lane) { return *fibers[self->tid.x / 32 * 32 + lane]; }
inline void entry() { body(); self->done = true; for (;;) yield(); }

inline void run(dim3 g, int threads, unsigned char* shared, size_t shared_bytes, std::function<void()> f) {
  constexpr size_t STACK = 256 << 10;
  grid = g; body = std::move(f);
  fibers.clear(); stacks.assign(threads * STACK, 0);
  for (int t = 0; t < threads; ++t) fibers.emplace_back(new Fiber);
  for (block.y = 0; block.y < g.y; ++block.y)
    for (block.x = 0; block.x < g.x; ++block.x) {
      for (size_t i = 0; i + 1 < shared_bytes; i += 2) { shared[i] = 0xff; shared[i + 1] = 0x7f; }
      for (int t = 0; t < threads; ++t) {
        Fiber& fb = *fibers[t];
        fb.tid = dim3(t, 0, 0); fb.done = false;
        getcontext(&fb.ctx);
        fb.ctx.uc_stack.ss_sp = &stacks[t * STACK]; fb.ctx.uc_stack.ss_size = STACK; fb.ctx.uc_link = nullptr;
        makecontext(&fb.ctx, entry, 0);
      }
      for (bool left = true; left;) {
        left = false;
        for (auto& fb : fibers)
          if (!fb->done) { self = fb.get(); swapcontext(&host, &self->ctx); left |= !fb->done; }
      }
    }
}

// mma.sync.m8n8k4: four independent 8x8x4 products per warp. Layouts: csrc/attention_sm70/prefill_attn_v2.cuh.
inline void mma884(float* d, const uint32_t* a, const uint32_t* b, bool b_is_col) {
  std::memcpy(self->ops, a, 8); std::memcpy(self->ops + 2, b, 8);
  sync_warp();
  const int lane = self->tid.x % 32, qp = lane % 16 / 4;
  auto half = [](const uint32_t* w, int i) { __half h[4]; std::memcpy(h, w, 8); return (float)h[i]; };
  auto thread = [&](int i) -> Fiber& { return lane_of(qp * 4 + i % 4 + 16 * (i / 4)); };
  float add[8];
  for (int p = 0; p < 4; ++p)
    for (int e = 0; e < 2; ++e) {
      const int row = (lane & 1) + 4 * (lane >= 16) + 2 * (p % 2), col = (lane & 2) + 4 * (p / 2) + e;
      float s = 0;
      for (int k = 0; k < 4; ++k)
        s += half(thread(row).ops, k) *
             (b_is_col ? half(thread(col).ops + 2, k) : half(lane_of(qp * 4 + k + 16 * (col / 4)).ops + 2, col % 4));
      add[2 * p + e] = s;
    }
  sync_warp();
  for (int i = 0; i < 8; ++i) d[i] += add[i];
}
}  // namespace cpu_cuda

#define threadIdx (cpu_cuda::self->tid)
#define blockIdx (cpu_cuda::block)
#define gridDim (cpu_cuda::grid)
inline void __syncthreads() { cpu_cuda::wait(cpu_cuda::whole, (int)cpu_cuda::fibers.size()); }
inline float __shfl_xor_sync(unsigned, float x, int mask) {
  cpu_cuda::self->lane[0] = x;
  cpu_cuda::sync_warp();
  const float y = cpu_cuda::lane_of((cpu_cuda::self->tid.x % 32) ^ mask).lane[0];
  cpu_cuda::sync_warp();
  return y;
}
inline bool __all_sync(unsigned, bool p) {
  cpu_cuda::self->lane[0] = p;
  cpu_cuda::sync_warp();
  bool all = true;
  for (int i = 0; i < 32; ++i) all &= cpu_cuda::lane_of(i).lane[0] != 0.f;
  cpu_cuda::sync_warp();
  return all;
}
