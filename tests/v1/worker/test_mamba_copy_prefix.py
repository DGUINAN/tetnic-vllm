# SPDX-License-Identifier: Apache-2.0
"""tetnic: mamba state copy funcs follow a per-group copyable prefix (groups sharing a mamba type may hold different
numbers of states; each copies the first min(len(funcs), len(states)))."""
import torch

from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.mamba_utils import num_state_copies, validate_mamba_state_copy_funcs

T = MambaAttentionBackendEnum.GDN_ATTN


def _spec(n):
    return MambaSpec(block_size=16, shapes=tuple((4, 8) for _ in range(n)), dtypes=tuple(torch.float32 for _ in range(n)),
                     mamba_type=T)


def test_longer_list_than_a_group_is_a_prefix():
    funcs = {T: tuple(object() for _ in range(5))}
    small, big = _spec(2), _spec(5)
    validate_mamba_state_copy_funcs({small: [0], big: [1]}, funcs)   # used to assert for the 2-state group
    assert num_state_copies(funcs, small) == 2 and num_state_copies(funcs, big) == 5


def test_shorter_list_still_copies_its_prefix():
    funcs = {T: (object(), object())}
    assert num_state_copies(funcs, _spec(4)) == 2
    validate_mamba_state_copy_funcs({_spec(4): [0]}, funcs)
