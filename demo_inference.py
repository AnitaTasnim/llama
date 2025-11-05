# Artur Andrzejak
# Demonstrating the inference of eqx-based llama model

import numpy as np
import jax.numpy as jnp
from transformers import AutoTokenizer, LlamaForCausalLM as HFLlamaForCausalLM
import torch
import equinox as eqx

import convert_weights
from llama_model_eqx import LlamaForCausalLM, LlamaConfig

# Helper function to convert PyTorch tensor to JAX array
def torch_to_jax(tensor):
    return jnp.array(tensor.detach().numpy())

# Helper function to compare PyTorch and JAX outputs
def assert_close(torch_output, jax_output, rtol=1e-5, atol=1e-5):
    np.testing.assert_allclose(torch_output.detach().numpy(), jax_output, rtol=rtol, atol=atol)

def load_pytorch_llama_model():
    model_name = "meta-llama/Llama-3.2-1B"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = HFLlamaForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    return tokenizer, model

def get_llama_config(hf_model):
    config = LlamaConfig(
        vocab_size=hf_model.config.vocab_size,
        hidden_size=hf_model.config.hidden_size,
        intermediate_size=hf_model.config.intermediate_size,
        num_hidden_layers=hf_model.config.num_hidden_layers,
        num_attention_heads=hf_model.config.num_attention_heads,
        num_key_value_heads=hf_model.config.num_key_value_heads,
        max_position_embeddings=hf_model.config.max_position_embeddings,
        rms_norm_eps=hf_model.config.rms_norm_eps,
        rope_theta=hf_model.config.rope_theta,
        attention_bias=hf_model.config.attention_bias
    )
    return config

def compare_llama_for_causal_lm(in_tokenizer, hf_model, eqx_config):
    eqx_model = convert_weights.core_convert_to_equinox(hf_model)

    input_text = "Hello, world!"
    input_ids = in_tokenizer(input_text, return_tensors="pt").input_ids
    position_ids = torch.arange(input_ids.shape[1])[None, :]

    # PyTorch forward pass
    with torch.no_grad():
        hf_output = hf_model(input_ids, position_ids=position_ids).logits

    # JAX forward pass
    eqx_output = eqx_model(jnp.array(input_ids), position_ids=jnp.array(position_ids))

    # Compare outputs
    assert_close(hf_output, eqx_output, rtol=0.1, atol=0.01)

    print("PyTorch and JAX/Equinox outputs match within tolerance.")


if __name__ == '__main__':
    tokenizer, torch_model = load_pytorch_llama_model()
    config = get_llama_config(torch_model)

    compare_llama_for_causal_lm(tokenizer, torch_model, config)
