import jax
import jax.numpy as jnp
import flax.linen as nn

class SparseSelectiveCache(nn.Module):
    top_k: int
    embed_dim: int

    @nn.compact
    def __call__(self, current_state, cache_keys, cache_values):
        """
        current_state: (batch, seq_len, embed_dim)
        cache_keys: (batch, memory_size, embed_dim) - Historical compressed states
        cache_values: (batch, memory_size, embed_dim)
        """
        assert current_state.ndim == 3, f"Expected current_state to be 3D, got {current_state.shape}"
        assert cache_keys.ndim == 3, f"Expected cache_keys to be 3D, got {cache_keys.shape}"
        assert cache_values.ndim == 3, f"Expected cache_values to be 3D, got {cache_values.shape}"

        # 1. Compute similarity scores using dot product attention
        # Einsum handles batching gracefully: (B, S, D) @ (B, M, D)^T -> (B, S, M)
        scores = jnp.einsum('bsd,bmd->bsm', current_state, cache_keys)

        # 2. Select Top-K relevant memory slots
        # lax.top_k is XLA-optimized and static-shape friendly
        topk_scores, topk_indices = jax.lax.top_k(scores, self.top_k)

        # 3. Softmax over the selected top-k elements for weighting
        attention_weights = nn.softmax(topk_scores, axis=-1)

        # 4. Gather the actual values from the memory matrix
        # Expand indices to gather across the embedding dimension
        batch_size, seq_len, _ = current_state.shape

        # Expand cache_values to match the seq_len dimension: (B, 1, M, D) -> broadcast to (B, S, M, D)
        expanded_cache_values = jnp.broadcast_to(
            jnp.expand_dims(cache_values, 1),
            (batch_size, seq_len, cache_values.shape[1], cache_values.shape[2])
        )

        gathered_values = jnp.take_along_axis(
            expanded_cache_values,
            topk_indices[..., None], # (B, S, top_k, 1)
            axis=2
        )
        # gathered_values shape: (B, S, top_k, D)

        # 5. Compute the weighted memory readout
        # (B, S, top_k) * (B, S, top_k, D) -> (B, S, D)
        memory_readout = jnp.einsum('bsk,bskd->bsd', attention_weights, gathered_values)

        assert memory_readout.shape == current_state.shape, f"Shape mismatch: {memory_readout.shape} != {current_state.shape}"
        return memory_readout
