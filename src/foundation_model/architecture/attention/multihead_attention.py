"""Multi-head and multi-query attention as explicit special cases of GQA.

* MHA: ``num_kv_heads == num_heads`` (every query head has its own key/value head).
* MQA: ``num_kv_heads == 1`` (all query heads share one key/value head; smallest KV cache).

Both reuse :class:`GroupedQueryAttention` so there is exactly one attention implementation to
test and optimize; these classes only enforce the head-count contract.
"""

from __future__ import annotations

from foundation_model.architecture.attention.grouped_query_attention import GroupedQueryAttention
from foundation_model.core.config import ModelConfig
from foundation_model.core.errors import ConfigError


class MultiHeadAttention(GroupedQueryAttention):
    """Standard causal multi-head self-attention."""

    def __init__(self, config: ModelConfig, layer_idx: int, attention_type: str = "global") -> None:
        if config.num_kv_heads != config.num_heads:
            raise ConfigError("MultiHeadAttention requires num_kv_heads == num_heads")
        super().__init__(config, layer_idx, attention_type)


class MultiQueryAttention(GroupedQueryAttention):
    """Causal multi-query self-attention (a single shared key/value head)."""

    def __init__(self, config: ModelConfig, layer_idx: int, attention_type: str = "global") -> None:
        if config.num_kv_heads != 1:
            raise ConfigError("MultiQueryAttention requires num_kv_heads == 1")
        super().__init__(config, layer_idx, attention_type)
