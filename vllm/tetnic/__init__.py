# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""tetnic KV policy managers.

`prompt_hold` is a leaf module (no vllm.v1.core imports) that the core
single-type manager imports for the `_PromptHoldMixin` base.

`managers` holds tetnic policy manager classes that extend core base
managers; it imports core, so only external consumers (attention layers,
tests) import it -- never the core.
"""
