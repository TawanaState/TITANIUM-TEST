To build the Project Titanium Proof of Concept (PoC) using **Gemma 3 270M** and **JAX/Flax**, the implementation needs to elegantly handle pure functional state, especially for the Test-Time Training (TTT) loop and the dynamic cache.

# SOURCES TO READ FROM
- https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/
- https://arxiv.org/abs/2501.00663
- https://medium.com/google-developer-experts/fine-tuning-gemma-3-on-tpu-for-medical-q-a-with-keras-and-jax-5de4186aba14
- https://gemma-llm.readthedocs.io/en/latest/colab_finetuning.html
- https://ai.google.dev/gemma/docs/tune
- https://wandb.ai/sauravmaheshkar/gemma/reports/Fine-tuning-Gemma-with-JAX--Vmlldzo5ODgyNDI2

Because you are working in Google Colab, memory efficiency is critical. We will utilize Flax's `nn.Module` and separate our variable collections (e.g., `params` for frozen weights, `fast_weights` for the TTT memory) so that `jax.grad` only computes gradients for the tiny dynamic subset, preventing Colab from running out of TPU/GPU memory.

Here are the guiding implementation snippets for the most complex architectural components of the Titanium PoC.

### 1. The Sparse Selective Cache (SSC) Router

The SSC is responsible for taking the current token's hidden state and efficiently pulling only the top-$k$ most relevant historical states from the memory checkpoint queue. The tricky part in JAX is ensuring the gathering mechanism is differentiable and statically sized.

```python
import jax
import jax.numpy as jnp
import flax.linen as nn

class SparseSelectiveCache(nn.Module):
    top_k: int = 4
    embed_dim: int = 2048 # Match Gemma 3 270M hidden size

    @nn.compact
    def __call__(self, current_state, cache_keys, cache_values):
        """
        current_state: (batch, seq_len, embed_dim)
        cache_keys: (batch, memory_size, embed_dim) - Historical compressed states
        cache_values: (batch, memory_size, embed_dim)
        """
        # 1. Compute similarity scores using dot product attention
        # Einsum handles batching gracefully
        scores = jnp.einsum('bsd,bmd->bsm', current_state, cache_keys)
        
        # 2. Select Top-K relevant memory slots
        # lax.top_k is XLA-optimized and static-shape friendly
        topk_scores, topk_indices = jax.lax.top_k(scores, self.top_k)
        
        # 3. Softmax over the selected top-k elements for weighting
        attention_weights = nn.softmax(topk_scores, axis=-1)
        
        # 4. Gather the actual values from the memory matrix
        # Expand indices to gather across the embedding dimension
        batch_size, seq_len, _ = current_state.shape
        gathered_values = jnp.take_along_axis(
            cache_values, 
            topk_indices[..., None], # Broadcast for gather
            axis=1
        )
        
        # 5. Compute the weighted memory readout
        memory_readout = jnp.einsum('bsk,bskd->bsd', attention_weights, gathered_values)
        
        return memory_readout

```

### 2. The Memory-As-A-Layer (MAL) Dual-MLP

This module contains the parallel "Persistent" (frozen baseline) and "Dynamic" (TTT updated) pathways. In Flax, the secret is to register them under different variable collections so you can easily freeze one and train the other.

```python
class DualMLP(nn.Module):
    hidden_dim: int = 4096 
    
    @nn.compact
    def __call__(self, x, memory_context):
        # Concatenate current state with the retrieved SSC memory
        fused_input = jnp.concatenate([x, memory_context], axis=-1)
        
        # --- Pathway 1: Persistent MLP (Frozen Base Knowledge) ---
        # Stored in the standard 'params' collection
        persistent_out = nn.Dense(self.hidden_dim, name='persistent_dense_1')(fused_input)
        persistent_out = nn.gelu(persistent_out)
        persistent_out = nn.Dense(x.shape[-1], name='persistent_dense_2')(persistent_out)
        
        # --- Pathway 2: Dynamic MLP (Fast Weights for Context) ---
        # Stored in a custom 'fast_weights' collection!
        # This isolates them from the main Gemma weights during the gradient step.
        dynamic_out = nn.Dense(self.hidden_dim, name='dynamic_dense_1',
                               collection='fast_weights')(fused_input)
        dynamic_out = nn.gelu(dynamic_out)
        dynamic_out = nn.Dense(x.shape[-1], name='dynamic_dense_2',
                               collection='fast_weights')(dynamic_out)
        
        # Combine representations (could also use a learned gating parameter here)
        return x + persistent_out + dynamic_out

```

### 3. The Pure-Functional Test-Time Training (TTT) Loop

Standard PyTorch requires complex `.retain_grad()` and graph hacking to train *during* inference. JAX handles this beautifully because functions are pure. You define a localized surrogate loss (the "surprise metric"), compute its gradient, and return a new set of weights on the fly.

```python
import optax

# Define a lightweight optimizer for the fast weights (e.g., standard SGD)
ttt_tx = optax.sgd(learning_rate=1e-3)

@jax.jit
def ttt_update_step(fast_weights, persistent_params, opt_state, current_state, target_state, memory_context):
    """
    Executes an inner-loop Test-Time Training update.
    This runs DURING generation/inference whenever a 'surprise' is detected.
    """
    
    def surprise_loss(fw):
        # We only pass 'fw' (fast_weights) to be differentiated.
        # persistent_params are passed as static context.
        variables = {'params': persistent_params, 'fast_weights': fw}
        
        # Forward pass through the MAL layer using Flax stateless apply
        predicted_state = DualMLP().apply(variables, current_state, memory_context)
        
        # The "Surprise Metric": L2 difference between expected next state and actual
        loss = jnp.mean((predicted_state - target_state) ** 2)
        return loss

    # Compute loss and gradients ONLY with respect to fast_weights
    loss_val, grads = jax.value_and_grad(surprise_loss)(fast_weights)
    
    # Apply gradients using optax
    updates, new_opt_state = ttt_tx.update(grads, opt_state, fast_weights)
    new_fast_weights = optax.apply_updates(fast_weights, updates)
    
    return new_fast_weights, new_opt_state, loss_val

```

### 4. Gemma 3 Injection Strategy (Colab Architecture)

You don't need to write Gemma 3 from scratch. You load the Hugging Face `FlaxGemmaForCausalLM`, extract its layers, and create a custom JAX scanning loop that interleaves the Hugging Face blocks with your new Titanium MAL module.

```python
# Pseudo-architecture mapping for your Colab execution loop

def titanium_forward_pass(gemma_params, titanium_params, input_ids):
    # 1. Standard Gemma 3 Token Embedding
    x = embed_tokens(input_ids, gemma_params['embedder'])
    
    # 2. Pass through early Gemma Blocks (e.g., layers 0-5)
    for i in range(6):
        x = gemma_block_apply(gemma_params[f'layer_{i}'], x)
        
    # 3. --- TITANIUM INJECTION POINT ---
    # Cache the state
    cache_keys, cache_values = update_cache(x)
    
    # Route via SSC
    memory_context = SparseSelectiveCache().apply(
        {'params': titanium_params['ssc']}, x, cache_keys, cache_values
    )
    
    # Pass through MAL (Dual-MLP)
    x = DualMLP().apply(
        {
            'params': titanium_params['mal_persistent'], 
            'fast_weights': titanium_params['mal_dynamic']
        }, 
        x, 
        memory_context
    )
    
    # 4. Pass through remaining Gemma Blocks (e.g., layers 6-11)
    for i in range(6, 12):
        x = gemma_block_apply(gemma_params[f'layer_{i}'], x)
        
    return language_modeling_head(x, gemma_params['lm_head'])

```

### Next Steps for Colab Execution:

1. **Initialize `fast_weights` safely:** When initializing the `DualMLP` in Flax, use `nn.initializers.zeros` for the final dense layer of the dynamic track. This ensures that at step $t=0$, the new module outputs $0$, meaning the architecture strictly matches the base Gemma 3 270M performance until TTT kicks in.
2. **Chunking:** Do not run `ttt_update_step` on every single token. In Colab, accumulate the "surprise loss" over chunks of 64 or 128 tokens, and run the gradient update once per chunk to maintain high generation speed.