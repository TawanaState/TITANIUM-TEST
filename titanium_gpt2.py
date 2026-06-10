import os
import sys
import jax
import jax.numpy as jnp
import flax.linen as nn
from flax.core.frozen_dict import unfreeze, freeze
import optax
from typing import Any, Dict, Tuple
from transformers.models.gpt2.modeling_flax_gpt2 import FlaxGPT2LMHeadModel
from transformers import AutoTokenizer
from transformers.models.gpt2.modeling_flax_gpt2 import FlaxGPT2Module

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'project-titanium-poc'))
from titanium.layers.ssc_router import SparseSelectiveCache
from titanium.layers.mal_layer import DualMLP
from titanium.loops.ttt_engine import ttt_update_step, create_ttt_optimizer

class TitaniumGPT2Wrapper(nn.Module):
    gpt2_module: nn.Module
    top_k: int
    hidden_dim: int

    def setup(self):
        self.ssc_router = SparseSelectiveCache(
            top_k=self.top_k,
            embed_dim=self.gpt2_module.config.n_embd,
            name="ssc"
        )
        self.mal_layer = DualMLP(
            hidden_dim=self.hidden_dim,
            name="mal"
        )

    def __call__(self, input_ids, cache_keys, cache_values, position_ids=None, attention_mask=None):
        if position_ids is None:
            position_ids = jnp.broadcast_to(jnp.arange(input_ids.shape[-1]), input_ids.shape)

        outputs = self.gpt2_module(input_ids, position_ids=position_ids, attention_mask=attention_mask, output_hidden_states=False)
        hidden_states = outputs[0]

        memory_context = self.ssc_router(hidden_states, cache_keys, cache_values)
        final_h = self.mal_layer(hidden_states, memory_context)
        return final_h

class TitaniumGPT2LMHead(nn.Module):
    titanium_base: TitaniumGPT2Wrapper
    vocab_size: int

    def setup(self):
        self.lm_head = nn.Dense(self.vocab_size, use_bias=False, name="lm_head")

    def __call__(self, input_ids, cache_keys, cache_values, position_ids=None, attention_mask=None):
        hidden_states = self.titanium_base(input_ids, cache_keys, cache_values, position_ids=position_ids, attention_mask=attention_mask)
        logits = self.lm_head(hidden_states)
        return logits, hidden_states

def get_real_weights(model_id="gpt2"):
    hf_model = FlaxGPT2LMHeadModel.from_pretrained(model_id)
    return hf_model.params, hf_model.config

def build_titanium_gpt2(model_id="gpt2", top_k=4, hidden_dim_mult=4):
    hf_params, config = get_real_weights(model_id)

    gpt2_module = FlaxGPT2Module(config=config)
    titanium_base = TitaniumGPT2Wrapper(
        gpt2_module=gpt2_module,
        top_k=top_k,
        hidden_dim=config.n_embd * hidden_dim_mult
    )
    model = TitaniumGPT2LMHead(
        titanium_base=titanium_base,
        vocab_size=config.vocab_size
    )

    rng = jax.random.PRNGKey(42)
    rng, init_rng = jax.random.split(rng)

    batch_size = 1
    seq_len = 32
    memory_size = 16
    d_model = config.n_embd

    dummy_input_ids = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    dummy_cache_keys = jax.random.normal(rng, (batch_size, memory_size, d_model))
    dummy_cache_values = jax.random.normal(rng, (batch_size, memory_size, d_model))

    variables = model.init(init_rng, dummy_input_ids, dummy_cache_keys, dummy_cache_values)

    # Unfreeze the dictionary directly if it's FrozenDict, otherwise if it's standard dict, just copy
    if hasattr(variables, 'unfreeze'):
        variables = variables.unfreeze()
    else:
        variables = dict(variables)

    if hasattr(variables['params'], 'unfreeze'):
        new_params = variables['params'].unfreeze()
    else:
        new_params = dict(variables['params'])

    new_params['titanium_base']['gpt2_module'] = hf_params['transformer']
    new_params['lm_head']['kernel'] = hf_params['transformer']['wte']['embedding'].T

    variables['params'] = freeze(new_params)
    variables = freeze(variables)

    return model, variables, config

if __name__ == "__main__":
    model, variables, config = build_titanium_gpt2()
    print("Successfully built TitaniumGPT2 with real HF weights!")
