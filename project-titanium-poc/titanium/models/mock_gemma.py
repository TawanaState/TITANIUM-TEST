import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Any, Dict, Tuple
from titanium.layers.ssc_router import SparseSelectiveCache
from titanium.layers.mal_layer import DualMLP
from titanium.config import TitaniumCpuPoCConfig

class MockGemmaBlock(nn.Module):
    """A simplistic placeholder for a transformer block."""
    hidden_dim: int

    @nn.compact
    def __call__(self, x):
        # A simple linear + gelu to simulate block processing
        h = nn.Dense(self.hidden_dim, name="fc1")(x)
        h = nn.gelu(h)
        h = nn.Dense(x.shape[-1], name="fc2")(h)
        return x + h

class InterleavedCausalModel(nn.Module):
    config: Any

    def setup(self):
        self.embed = nn.Dense(self.config.d_model, name="embed")
        self.block_pre = MockGemmaBlock(hidden_dim=self.config.hidden_dim, name="block_pre")

        self.ssc_router = SparseSelectiveCache(
            top_k=self.config.top_k,
            embed_dim=self.config.d_model,
            name="ssc"
        )
        self.mal_layer = DualMLP(
            hidden_dim=self.config.hidden_dim,
            name="mal"
        )

        self.block_post = MockGemmaBlock(hidden_dim=self.config.hidden_dim, name="block_post")
        self.lm_head = nn.Dense(self.config.d_model, name="lm_head") # Simulate vocab size as d_model for PoC

    def __call__(self, x: jnp.ndarray, cache_keys: jnp.ndarray, cache_values: jnp.ndarray) -> jnp.ndarray:
        """
        x: (batch_size, chunk_size, d_model)
        cache_keys: (batch_size, memory_size, d_model)
        cache_values: (batch_size, memory_size, d_model)
        """
        # Embed
        h = self.embed(x)

        # Pre-MAL blocks
        h = self.block_pre(h)

        # SSC Routing
        memory_context = self.ssc_router(h, cache_keys, cache_values)

        # Memory-as-a-Layer
        h = self.mal_layer(h, memory_context)

        # Post-MAL blocks
        h = self.block_post(h)

        # LM Head
        logits = self.lm_head(h)
        return logits

def simulate_streaming_forward(
    model: nn.Module,
    variables: Dict[str, Any],
    sequence_chunks: jnp.ndarray,
    initial_cache_keys: jnp.ndarray,
    initial_cache_values: jnp.ndarray
) -> Tuple[jnp.ndarray, Tuple[jnp.ndarray, jnp.ndarray]]:
    """
    Simulates streaming forward pass using lax.scan over chunks.
    sequence_chunks: (num_chunks, batch_size, chunk_size, d_model)
    Returns: output_logits, (final_cache_keys, final_cache_values)
    """

    def scan_step(carry, chunk_input):
        cache_keys, cache_values = carry

        # Forward pass on the chunk
        logits = model.apply(variables, chunk_input, cache_keys, cache_values)

        # For simplicity in this PoC, we append the mean-pooled state of the chunk to the cache.
        # Ensure we maintain the cache size constraint (could also implement rolling buffer here).
        # We will just append the chunk's mean to the end and discard the oldest if necessary.
        chunk_key_val = jnp.mean(chunk_input, axis=1, keepdims=True) # (B, 1, D)

        new_cache_keys = jnp.concatenate([cache_keys[:, 1:, :], chunk_key_val], axis=1)
        new_cache_values = jnp.concatenate([cache_values[:, 1:, :], chunk_key_val], axis=1)

        new_carry = (new_cache_keys, new_cache_values)
        return new_carry, logits

    initial_carry = (initial_cache_keys, initial_cache_values)
    final_carry, all_logits = jax.lax.scan(scan_step, initial_carry, sequence_chunks)

    return all_logits, final_carry
