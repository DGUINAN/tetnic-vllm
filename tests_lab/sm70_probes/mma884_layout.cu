// Probe: confirm the register layouts of mma.sync.m8n8k4 (f16 in, f32 acc)
// on sm_70 against the layouts assumed by tetnic's prefill kernel v2.
// Each quad pair QP q (lanes 4q..4q+3 and 4q+16..4q+19) computes an
// independent 8x8x4 product. Within a QP, i = lane%4 + 4*(lane>=16):
//   A .row : thread holds A[i][0..3]
//   B .col : thread holds B[0..3][i]
//   B .row : thread holds B[k][j] for k = lane%4, j = 4*(lane>=16) + 0..3
//   C f32  : c[2*p + e] = C[r][c] with p = n*2 + m (m,n in {0,1}),
//            r = (lane&1) + 4*(lane>=16) + 2*m, c = (lane&2) + 4*n + e
// Prints max |diff| vs a host reference per variant. Build:
//   nvcc -arch=sm_70 -O2 mma884_layout.cu -o /tmp/mma884 && /tmp/mma884
#include <cstdio>
#include <cmath>
#include <cuda_fp16.h>

__device__ void mma_rc(float* d, const unsigned* a, const unsigned* b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
        "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}
__device__ void mma_rr(float* d, const unsigned* a, const unsigned* b) {
  asm volatile(
      "mma.sync.aligned.m8n8k4.row.row.f32.f16.f16.f32 "
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
      "{%0,%1,%2,%3,%4,%5,%6,%7};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]),
        "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
      : "r"(a[0]), "r"(a[1]), "r"(b[0]), "r"(b[1]));
}

// A[q][8][4], B[q][4][8], C[q][8][8] per quad pair q.
__global__ void probe(const __half* A, const __half* B, float* C, bool brow) {
  const int lane = threadIdx.x, q = (lane % 16) / 4, hi = lane >= 16;
  const int i = lane % 4 + 4 * hi;
  __half a[4], b[4];
  for (int k = 0; k < 4; ++k) a[k] = A[q * 32 + i * 4 + k];
  if (!brow) {
    for (int k = 0; k < 4; ++k) b[k] = B[q * 32 + k * 8 + i];
  } else {
    const int k = lane % 4;
    for (int j = 0; j < 4; ++j) b[j] = B[q * 32 + k * 8 + 4 * hi + j];
  }
  float d[8] = {};
  if (brow) mma_rr(d, (unsigned*)a, (unsigned*)b);
  else mma_rc(d, (unsigned*)a, (unsigned*)b);
  for (int p = 0; p < 4; ++p) {
    const int m = p % 2, n = p / 2;
    for (int e = 0; e < 2; ++e) {
      const int r = (lane & 1) + 4 * hi + 2 * m, c = (lane & 2) + 4 * n + e;
      C[q * 64 + r * 8 + c] = d[2 * p + e];
    }
  }
}

int main() {
  __half hA[128], hB[128];
  float fA[128], fB[128], ref[256], out[256];
  for (int i = 0; i < 128; ++i) {
    fA[i] = (float)((i * 37 % 11) - 5) / 4.f;
    fB[i] = (float)((i * 53 % 13) - 6) / 4.f;
    hA[i] = __float2half(fA[i]);
    hB[i] = __float2half(fB[i]);
  }
  for (int q = 0; q < 4; ++q)
    for (int r = 0; r < 8; ++r)
      for (int c = 0; c < 8; ++c) {
        float s = 0;
        for (int k = 0; k < 4; ++k) s += fA[q * 32 + r * 4 + k] * fB[q * 32 + k * 8 + c];
        ref[q * 64 + r * 8 + c] = s;
      }
  __half *dA, *dB;
  float* dC;
  cudaMalloc(&dA, sizeof(hA));
  cudaMalloc(&dB, sizeof(hB));
  cudaMalloc(&dC, sizeof(out));
  cudaMemcpy(dA, hA, sizeof(hA), cudaMemcpyHostToDevice);
  cudaMemcpy(dB, hB, sizeof(hB), cudaMemcpyHostToDevice);
  for (int brow = 0; brow < 2; ++brow) {
    cudaMemset(dC, 0, sizeof(out));
    probe<<<1, 32>>>(dA, dB, dC, brow);
    cudaMemcpy(out, dC, sizeof(out), cudaMemcpyDeviceToHost);
    float err = 0;
    for (int i = 0; i < 256; ++i) err = fmaxf(err, fabsf(out[i] - ref[i]));
    printf("%s: max |diff| = %g %s\n", brow ? "A.row B.row" : "A.row B.col", err,
           err == 0 ? "LAYOUT OK" : "LAYOUT WRONG");
  }
  return 0;
}
