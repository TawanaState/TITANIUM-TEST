# Project Titanium Proof of Concept: Implementation Report

## Overview
This report details the lessons learned, discoveries, and best practices uncovered during the implementation of the Project Titanium Proof of Concept using JAX, Flax, and Optax. The project successfully demonstrates a localized, continuous-context developer engine featuring a Sparse Selective Cache (SSC) and a Memory-As-A-Layer (MAL) component with online Test-Time Training (TTT).

## Key Discoveries & Technical Learnings

### 1. Flax Variable Isolation for TTT
**Challenge:** Standard deep learning workflows assume all parameters are trained together or selectively frozen via stop-gradients. For Titanium, the Test-Time Training loop required extremely precise variable isolation: we needed to update *only* the "Dynamic Pathway" of the Dual-MLP (the `fast_weights`) while keeping the baseline Gemma 3 representation (the `params`) completely immutable during inference.
**Discovery:** Flax's `nn.Dense` inherently registers variables under the `params` collection. Attempting to pass `collection='fast_weights'` to `nn.Dense` resulted in a `TypeError`.
**Solution:** We had to bypass `nn.Dense` and explicitly use `self.variable` to construct a custom `fast_dense` function. This allowed us to explicitly label the dynamic track variables as belonging to the `fast_weights` collection. During the functional TTT update via `jax.value_and_grad`, we then passed *only* the `fast_weights` dictionary to the loss function, guaranteeing that JAX calculated gradients and applied updates exclusively to the dynamic pathway.

### 2. PRNG and Initialization with Custom Collections
**Challenge:** Initializing variables via `self.variable` requires a PRNG key. However, when binding a model for inference or testing (using `model.bind(variables)`), PRNG keys are not typically available, leading to an `InvalidRngError` when Flax attempts to evaluate `self.make_rng('params')`.
**Discovery:** Flax evaluates the initialization function passed to `self.variable` *only if the variable does not already exist*. However, the arguments to `self.variable` (like `self.make_rng`) are evaluated eagerly in Python before the function call is made.
**Solution:** We implemented a check using `self.has_variable('fast_weights', f'{name}_kernel')` to conditionally fetch the PRNG key. If the variable is already initialized, we pass `None` for the RNG key and use a lambda to defer the execution of the initialization function, preventing the `InvalidRngError` during bound inference.

### 3. Differentiable Sparse Selective Cache (SSC) Routing
**Challenge:** We needed to pull the Top-K most relevant historical states from the memory checkpoint queue efficiently. This gather operation had to be JIT-compatible and maintain static shapes to avoid triggering XLA recompilations.
**Discovery:** JAX's `jax.lax.top_k` handles static Top-K selection perfectly. However, cleanly applying the indices returned by `top_k` to the `cache_values` tensor required careful broadcasting.
**Solution:** We used `jnp.take_along_axis`. Critically, to align the dimensions correctly, we first broadcasted the `cache_values` (which originally lacked a sequence-length dimension) across the sequence length dimension using `jnp.broadcast_to`, and then applied the `take_along_axis` operation on the memory slot dimension.

### 4. Zero-Initialization Guard for Seamless Integration
**Challenge:** The MAL layer is injected into the middle of a pre-trained language model. We needed to guarantee that, at step `t=0` (before any TTT updates), the MAL layer's output matches the baseline model's hidden representation exactly.
**Solution:** We successfully initialized the final linear projection of the Dynamic Pathway with `nn.initializers.zeros`. Since the Persistent Pathway relies on frozen base weights and the Dynamic Pathway starts by outputting pure zeros, the structural language baseline remains uncorrupted out-of-the-box.

### 5. Efficient Streaming with `jax.lax.scan`
**Challenge:** Processing long sequences sequentially could lead to quadratic memory growth (OOM errors) if standard transformer attention mechanisms were used.
**Discovery:** By chunking the sequence and using `jax.lax.scan`, we transformed the forward pass into a localized loop. The scan loop maintains the streaming `cache_keys` and `cache_values` as its carry state, explicitly scaling linearly $\mathcal{O}(NL)$ rather than quadratically. Our XLA compilation tests verified this linear scaling profile successfully.

## Conclusion
JAX's pure functional paradigm proved to be uniquely powerful for this architecture. By treating the model's forward pass as a stateless transformation and separating variable collections explicitly, we constructed an inner-loop TTT mechanism that avoids the graph-mutation complexities associated with PyTorch. The resulting PoC is computationally efficient, strictly differentiable where needed, and perfectly suited for continuous local adaptation.