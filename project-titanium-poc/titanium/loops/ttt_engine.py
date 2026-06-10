import jax
import jax.numpy as jnp
import optax
from typing import Any, Dict, Tuple
from titanium.layers.mal_layer import DualMLP

def create_ttt_optimizer(learning_rate: float = 1e-3) -> optax.GradientTransformation:
    """Creates the optimizer for the fast weights."""
    return optax.sgd(learning_rate=learning_rate)

@jax.jit(static_argnames=['hidden_dim', 'tx'])
def ttt_update_step(
    hidden_dim: int,
    fast_weights: Dict[str, Any],
    persistent_params: Dict[str, Any],
    opt_state: optax.OptState,
    current_state: jnp.ndarray,
    target_state: jnp.ndarray,
    memory_context: jnp.ndarray,
    tx: optax.GradientTransformation
) -> Tuple[Dict[str, Any], optax.OptState, jnp.ndarray, Dict[str, Any]]:
    """
    Executes an inner-loop Test-Time Training update functionally.
    Returns: (new_fast_weights, new_opt_state, loss_val, gradients)
    """

    def surprise_loss(fw: Dict[str, Any]) -> jnp.ndarray:
        # We only pass 'fw' (fast_weights) to be differentiated.
        # persistent_params are passed as static context.
        variables = {'params': persistent_params, 'fast_weights': fw}

        # Forward pass through the MAL layer using Flax stateless apply
        predicted_state = DualMLP(hidden_dim=hidden_dim).apply(
            variables, current_state, memory_context
        )

        # The "Surprise Metric": L2 difference between expected next state and actual
        loss = jnp.mean((predicted_state - target_state) ** 2)
        return loss

    # Compute loss and gradients ONLY with respect to fast_weights
    loss_val, grads = jax.value_and_grad(surprise_loss)(fast_weights)

    # Apply gradients using optax
    updates, new_opt_state = tx.update(grads, opt_state, fast_weights)
    new_fast_weights = optax.apply_updates(fast_weights, updates)

    return new_fast_weights, new_opt_state, loss_val, grads
