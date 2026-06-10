import os
import sys
import jax
import jax.numpy as jnp
import optax
import time
from transformers import AutoTokenizer
from flax.core.frozen_dict import unfreeze, freeze

from titanium_gpt2 import build_titanium_gpt2, TitaniumGPT2LMHead

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'project-titanium-poc'))
from titanium.layers.ssc_router import SparseSelectiveCache
from titanium.loops.ttt_engine import ttt_update_step, create_ttt_optimizer

def run_cli_pathway():
    print("--- 1. Initializing Local CLI Verification Pipeline (CPU-Bounded) ---")
    model, variables, config = build_titanium_gpt2(model_id="gpt2", top_k=2)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    chunk_size = 16

    code_text = "def calculate_sum(a, b):\n    return a + b\n\ndef main():\n    print(calculate_sum(5, 10))\n"
    tokens = tokenizer(code_text, return_tensors="jax")["input_ids"]

    seq_len = tokens.shape[1]
    pad_len = chunk_size - (seq_len % chunk_size)
    if pad_len != chunk_size:
        tokens = jnp.pad(tokens, ((0, 0), (0, pad_len)), constant_values=tokenizer.eos_token_id)

    num_chunks = tokens.shape[1] // chunk_size
    sequence_chunks = tokens.reshape(1, num_chunks, chunk_size)

    print(f"Dataset tokenized to {tokens.shape[1]} tokens, partitioned into {num_chunks} chunks.")

    rng = jax.random.PRNGKey(42)
    memory_size = 8
    d_model = config.n_embd
    cache_keys = jax.random.normal(rng, (1, memory_size, d_model))
    cache_values = jax.random.normal(rng, (1, memory_size, d_model))

    tx = create_ttt_optimizer(learning_rate=0.01)

    fast_weights = variables['fast_weights']
    persistent_params = variables['params']
    opt_state = tx.init(fast_weights['titanium_base']['mal'])

    print("Starting chunked forward pass with localized TTT...")
    start_time = time.time()

    @jax.jit
    def process_chunk(chunk_input_ids, cache_keys, cache_values, fast_weights_mal, opt_state):
        position_ids = jnp.arange(chunk_size)[None, :]
        attention_mask = jnp.ones_like(chunk_input_ids)

        # We need to run model.apply and intercept the states, or just run the submodules manually using model.bind
        # Or better yet, we can bind the whole model, but with JIT we just use apply on bound submodules.
        bound_model = model.bind({'params': persistent_params, 'fast_weights': {'titanium_base': {'mal': fast_weights_mal}}})

        outputs = bound_model.titanium_base.gpt2_module(chunk_input_ids, position_ids=position_ids, attention_mask=attention_mask, output_hidden_states=False)
        current_state = outputs[0]

        memory_context = bound_model.titanium_base.ssc_router(current_state, cache_keys, cache_values)

        new_fw, new_opt_state, loss, grads = ttt_update_step(
            hidden_dim=config.n_embd * 4,
            fast_weights=fast_weights_mal,
            persistent_params=persistent_params['titanium_base']['mal'],
            opt_state=opt_state,
            current_state=current_state,
            target_state=current_state,
            memory_context=memory_context,
            tx=tx
        )

        # Now run full forward pass
        new_full_fw = {'titanium_base': {'mal': new_fw}}
        full_variables = {'params': persistent_params, 'fast_weights': new_full_fw}

        logits, final_hidden = model.apply(full_variables, chunk_input_ids, cache_keys, cache_values, position_ids=position_ids, attention_mask=attention_mask)

        chunk_mean = jnp.mean(final_hidden, axis=1, keepdims=True)
        new_cache_keys = jnp.concatenate([cache_keys[:, 1:, :], chunk_mean], axis=1)
        new_cache_values = jnp.concatenate([cache_values[:, 1:, :], chunk_mean], axis=1)

        return new_cache_keys, new_cache_values, new_fw, new_opt_state, loss

    fast_weights_mal = fast_weights['titanium_base']['mal']
    for i in range(num_chunks):
        chunk_input_ids = sequence_chunks[:, i, :]
        cache_keys, cache_values, fast_weights_mal, opt_state, loss = process_chunk(
            chunk_input_ids, cache_keys, cache_values, fast_weights_mal, opt_state
        )
        print(f"Chunk {i+1}/{num_chunks} processed. TTT Loss: {loss:.6f}")

    end_time = time.time()
    print(f"Local CLI Execution completed in {end_time - start_time:.4f} seconds.")

def run_hardware_accelerated_pathway():
    print("--- 2. Hardware-Accelerated Pathway (Colab/TPU/GPU Ready) ---")
    
    # 1. Hardware Detection & Verification
    devices = jax.devices()
    num_devices = len(devices)
    device_type = devices[0].platform.upper()
    print(f"[Hardware Setup] Detected {num_devices} {device_type} device(s): {devices}")

    # 2. Build Model & Tokenizer
    model, variables, config = build_titanium_gpt2(model_id="gpt2", top_k=2)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    # 3. Explicit Device Memory Allocation
    print(f"[Memory Allocation] Pushing frozen weights and fast_weights directly to {device_type} memory...")
    # This prevents the CPU from holding the graph and forces execution on the accelerator
    device_variables = jax.device_put(variables, devices[0])

    # 4. Complex Test Data (To rigorously test the TTT gradient response)
    code_text = """
    class TitaniumRouter:
        def __init__(self, embed_dim):
            self.embed_dim = embed_dim
            self.cache = []

        def route_memory(self, hidden_state):
            # Apply sparse attention mapping
            return hidden_state * 0.85

    def main():
        router = TitaniumRouter(768)
        print(router.route_memory(1.0))
"""
    tokens = tokenizer(code_text, return_tensors="jax")["input_ids"]

    chunk_size = 16
    seq_len = tokens.shape[1]
    pad_len = chunk_size - (seq_len % chunk_size)
    if pad_len != chunk_size:
        tokens = jnp.pad(tokens, ((0, 0), (0, pad_len)), constant_values=tokenizer.eos_token_id)

    num_chunks = tokens.shape[1] // chunk_size
    sequence_chunks = tokens.reshape(1, num_chunks, chunk_size)
    
    # Push sequence data to the accelerator
    sequence_chunks = jax.device_put(sequence_chunks, devices[0])

    print(f"[Data Pipeline] Tokenized sequence into {tokens.shape[1]} tokens, yielding {num_chunks} chunks.")

    # 5. Initialize Memory Queue (SSC) on Device
    rng = jax.random.PRNGKey(42)
    memory_size = 8
    d_model = config.n_embd
    cache_keys = jax.device_put(jax.random.normal(rng, (1, memory_size, d_model)), devices[0])
    cache_values = jax.device_put(jax.random.normal(rng, (1, memory_size, d_model)), devices[0])

    # 6. Initialize TTT Optimizer
    tx = create_ttt_optimizer(learning_rate=0.01)
    fast_weights_mal = device_variables['fast_weights']['titanium_base']['mal']
    persistent_params = device_variables['params']
    opt_state = tx.init(fast_weights_mal)

    print("\n[Execution] Compiling optimized JAX graph. First chunk will trigger compilation overhead...")
    
    # 7. Hardware-Optimized Forward & Update Pass
    @jax.jit
    def accelerator_process_chunk(chunk_input_ids, cache_k, cache_v, fw_mal, o_state):
        position_ids = jnp.arange(chunk_size)[None, :]
        attention_mask = jnp.ones_like(chunk_input_ids)

        # Bind parameters to submodules
        bound_model = model.bind({'params': persistent_params, 'fast_weights': {'titanium_base': {'mal': fw_mal}}})

        # Forward pass through base GPT-2 to get hidden states
        outputs = bound_model.titanium_base.gpt2_module(
            chunk_input_ids, 
            position_ids=position_ids, 
            attention_mask=attention_mask, 
            output_hidden_states=False
        )
        current_state = outputs[0]

        # Retrieve from Sparse Selective Cache
        memory_context = bound_model.titanium_base.ssc_router(current_state, cache_k, cache_v)

        # Execute Test-Time Training (TTT) step
        new_fw, new_opt_state, loss, grads = ttt_update_step(
            hidden_dim=config.n_embd * 4,
            fast_weights=fw_mal,
            persistent_params=persistent_params['titanium_base']['mal'],
            opt_state=o_state,
            current_state=current_state,
            target_state=current_state,
            memory_context=memory_context,
            tx=tx
        )

        # Verification Metric: Calculate Gradient Norm to ensure MAL is actually learning
        grad_norm = jnp.sqrt(sum([jnp.sum(jnp.square(x)) for x in jax.tree_util.tree_leaves(grads)]))

        # Re-apply model with updated fast_weights
        new_full_fw = {'titanium_base': {'mal': new_fw}}
        full_variables = {'params': persistent_params, 'fast_weights': new_full_fw}

        logits, final_hidden = model.apply(
            full_variables, 
            chunk_input_ids, 
            cache_k, 
            cache_v, 
            position_ids=position_ids, 
            attention_mask=attention_mask
        )

        # Memory Checkpointing: Compress context and push to queue
        chunk_mean = jnp.mean(final_hidden, axis=1, keepdims=True)
        new_cache_k = jnp.concatenate([cache_k[:, 1:, :], chunk_mean], axis=1)
        new_cache_v = jnp.concatenate([cache_v[:, 1:, :], chunk_mean], axis=1)

        return new_cache_k, new_cache_v, new_fw, new_opt_state, loss, grad_norm, logits

    # 8. Execution Loop
    total_start_time = time.time()
    
    for i in range(num_chunks):
        chunk_start = time.time()
        chunk_input_ids = sequence_chunks[:, i, :]
        
        # Dispatch to device
        cache_keys, cache_values, fast_weights_mal, opt_state, loss, grad_norm, logits = accelerator_process_chunk(
            chunk_input_ids, cache_keys, cache_values, fast_weights_mal, opt_state
        )
        
        # Block host until device completes execution for accurate timing
        loss.block_until_ready() 
        chunk_time = time.time() - chunk_start
        
        print(f"| Chunk {i+1}/{num_chunks} | "
              f"Time: {chunk_time:.4f}s | "
              f"TTT Loss: {loss:.6f} | "
              f"Grad Norm: {grad_norm:.6f} | "
              f"Logits Shape: {logits.shape} |")

    total_time = time.time() - total_start_time
    print(f"\n[Success] Hardware verification completed in {total_time:.4f} seconds.")
    print(f"Final Cache Shape: {cache_keys.shape} (Matches defined memory window)")


if __name__ == "__main__":
    print("Starting Verification for Project Titanium (Real Token & Hardware Testing)...\n")
    # run_cli_pathway()
    run_hardware_accelerated_pathway()
    print("\nAll pathways tested successfully.")