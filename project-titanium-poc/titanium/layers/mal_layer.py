import jax
import jax.numpy as jnp
import flax.linen as nn

class DualMLP(nn.Module):
    hidden_dim: int

    @nn.compact
    def __call__(self, x, memory_context):
        assert x.ndim == 3, f"Expected x to be 3D, got {x.shape}"
        assert memory_context.ndim == 3, f"Expected memory_context to be 3D, got {memory_context.shape}"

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

        # We must implement custom layers to put them in the fast_weights collection.
        # nn.Dense natively puts variables in 'params'. We'll use self.variable directly.
        def fast_dense(inputs, features, name, kernel_init=nn.initializers.lecun_normal(), bias_init=nn.initializers.zeros):
            # For random initialization of variables, if make_rng('params') fails because it's not available in bound mode without PRNGs,
            # we can pass it, or we can use the default initialization pattern with `self.param` which automatically registers under 'params'.
            # Wait, we want them under 'fast_weights'.
            # We can just check if they are initialized or if we are initializing.
            # `self.variable` handles the RNG implicitly if we use it directly as long as RNGs are passed during init.
            # When calling `init()`, we provide `rngs={'params': rng}`.

            # During bind(), RNG is not present, but variables are already initialized!
            # So `self.variable` with an init_fn will just return the existing variable and not call the init_fn.
            # But `self.make_rng('params')` raises an error if RNG is not available!
            # We can use a lambda that fetches a dummy RNG or None since it won't be used.
            # Actually, the standard way is to pass `None` if we just want to retrieve the variable, or a dummy if it doesn't need rng.

            # Instead of make_rng, we define a helper function to avoid evaluating make_rng if initialized.
            is_initialized = self.has_variable('fast_weights', f'{name}_kernel')
            rng_key = self.make_rng('params') if not is_initialized else None

            kernel = self.variable('fast_weights', f'{name}_kernel', lambda rng: kernel_init(rng, (inputs.shape[-1], features), inputs.dtype), rng_key)
            bias = self.variable('fast_weights', f'{name}_bias', lambda rng: bias_init(rng, (features,), inputs.dtype), rng_key)
            return jnp.dot(inputs, kernel.value) + bias.value

        dynamic_out = fast_dense(fused_input, self.hidden_dim, 'dynamic_dense_1')
        dynamic_out = nn.gelu(dynamic_out)

        # Initialize the final dense layer of the Dynamic Track using nn.initializers.zeros
        dynamic_out = fast_dense(dynamic_out, x.shape[-1], 'dynamic_dense_2',
                                 kernel_init=nn.initializers.zeros,
                                 bias_init=nn.initializers.zeros)

        # Combine representations
        out = x + persistent_out + dynamic_out
        assert out.shape == x.shape, f"Shape mismatch: {out.shape} != {x.shape}"
        return out
