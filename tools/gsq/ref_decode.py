"""Reference decoder for ISTA-DASLab GSQ 'pack-quantized' (compressed-tensors) checkpoints.

Ground truth for the Vulkan kernels (tetnic amd5900). Conventions (from IST-DASLab/GSQ src/quantization/humming_pack.py `_unpack_ct_int32`
and the checkpoint's quantization_config): int32 words hold 32/num_bits codes, LSB-first along the input dimension; unsigned code u in [0, 2^bits);
signed value = u - 2^(bits-1) (symmetric, no zero point); weight = value * scale[group], group_size 128 along input features.
2-bit experts: codebook {-2,-1,0,+1}. 8-bit: attention, linear_attn, shared experts (group 128), lm_head (per-channel).
"""
import numpy as np


def unpack(packed: np.ndarray, bits: int) -> np.ndarray:
    """int32 [N, K*bits/32] -> uint8/uint16 codes [N, K], LSB-first."""
    per = 32 // bits
    p = packed.astype(np.uint32)
    shifts = (np.arange(per, dtype=np.uint32) * bits)
    codes = (p[..., None] >> shifts) & ((1 << bits) - 1)
    return codes.reshape(packed.shape[0], -1).astype(np.int16)


def dequant(packed: np.ndarray, scale: np.ndarray, bits: int, group: int = 128) -> np.ndarray:
    """-> float32 [N, K]."""
    codes = unpack(packed, bits) - (1 << (bits - 1))
    n, k = codes.shape
    s = scale.astype(np.float32)
    if s.shape[1] == 1:  # per-channel
        return codes.astype(np.float32) * s
    return (codes.reshape(n, k // group, group).astype(np.float32) * s[:, :, None]).reshape(n, k)


def matvec_ref(packed, scale, bits, x, group=128):
    return dequant(packed, scale, bits, group) @ x.astype(np.float32)
