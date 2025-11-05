# Artur Andrzejak, March 2025
# Converts weights for Llama LLMs from PyTorch to Equinox/JAX


import jax_environment
import re
#import json
import numpy as np
import jax.numpy as jnp
#from transformers import AutoTokenizer, LlamaForCausalLM as HFLlamaForCausalLM
import torch
import equinox as eqx
from llama_model_eqx import LlamaForCausalLM, LlamaConfig
import model_persistence as mp


def get_eqx_config_from_pytorch_model(pytorch_model):
    """ Extracts the configuration from a PyTorch model and creates an Equinox config."""
    config = LlamaConfig(
        vocab_size=pytorch_model.config.vocab_size,
        hidden_size=pytorch_model.config.hidden_size,
        intermediate_size=pytorch_model.config.intermediate_size,
        num_hidden_layers=pytorch_model.config.num_hidden_layers,
        num_attention_heads=pytorch_model.config.num_attention_heads,
        num_key_value_heads=pytorch_model.config.num_key_value_heads,
        max_position_embeddings=pytorch_model.config.max_position_embeddings,
        rms_norm_eps=pytorch_model.config.rms_norm_eps,
        rope_theta=pytorch_model.config.rope_theta,
        attention_bias=pytorch_model.config.attention_bias
    )
    return config


def torch_to_jax(tensor):
    """ Helper function to convert PyTorch tensor to JAX array """
    return jnp.array(tensor.detach().numpy())


def parse_attribute_path(attribute_path: str):
    """ Parses an attribute path string with potential indexing into components.
        For example, 'a.b.c[0].d[5].e' becomes ['a', 'b', 'c', 0, 'd', 5, 'e'].
    """
    # Regex to find either:
    # 1. \w+ : One or more word characters (attribute name)
    # 2. \[\d+\] : An opening bracket, one or more digits, a closing bracket (index)
    # It finds these segments separated by '.' implicitly.
    segments = re.findall(r'\w+|\[\d+\]', attribute_path)

    parts = []
    for segment in segments:
        if segment.startswith('['):
            parts.append(int(segment[1:-1]))
        else:
            # Otherwise, it's an attribute name
            parts.append(segment)
    return parts


def attrgetter_with_indexing(attribute_path: str):
    """ Enhances the standard operator.attrgetter with capability to handle indexing.
        Indices in path elements should have the format coll[index], e.g. a.b.c[0].d[5].e
    """
    # Split the path into attributes (-> str) and indexes (-> int)
    parts = parse_attribute_path(attribute_path)

    # Create a function to resolve the path
    def g(obj):
        for part in parts:
            if isinstance(part, int):
                obj = obj[part]
            else:
                obj = getattr(obj, part)
        return obj

    return g


def copy_array_via_attribute_path(pytorch_model, eqx_model, attribute_path, divergent_eqx_path=None):
    """
    Copies a weight array from PyTorch model to Equinox model using attribute path provided as a string.
    PyTorch and Equinox paths are assumed to be the same, otherwise divergent_eqx_path can be provided.
    """

    print(f"Copying weights at: {attribute_path} (divergent path: {divergent_eqx_path})")

    # Get the source weight from the PyTorch model
    weight_getter = attrgetter_with_indexing(attribute_path)
    source_weight = weight_getter(pytorch_model)
    # Get eqx path as a lambda function
    if divergent_eqx_path is not None:
        eqx_att_getter = attrgetter_with_indexing(divergent_eqx_path)
    else:
        eqx_att_getter = attrgetter_with_indexing(attribute_path)

    # Copy the converted weight to the Equinox model
    eqx_model_out = eqx.tree_at(eqx_att_getter, eqx_model, torch_to_jax(source_weight))
    return eqx_model_out


# Constants for weight names of the Llama model
LAYER_WEIGHT_NAMES = [
    "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
    "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight",
    "mlp.down_proj.weight", "input_layernorm.weight", "post_attention_layernorm.weight"
]

MAIN_MODEL_WEIGHT_PATHS = [
    "model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"
]


def copy_llama_weights_from_pytorch_to_equinox(pytorch_model, empty_eqx_model):
    """
    Copies weights from a PyTorch Llama model to an Equinox Llama model.
    :param pytorch_model: PyTorch model to copy weights from.
    :param empty_eqx_model: Reference ('empty') Equinox model to copy weights to.
    :return: eqx_model with weights copied from PyTorch model.
    """

    def copy_layer_weights(pytorch_model, eqx_model, layer, layer_idx):
        """ Copies weights for a specific layer from PyTorch model to Equinox model. """
        path_prefix = f"model.layers[{layer_idx}]"
        for weight_name in LAYER_WEIGHT_NAMES:
            eqx_model = copy_array_via_attribute_path(
                pytorch_model, eqx_model, f"{path_prefix}.{weight_name}"
            )
        return eqx_model

    # Copy weights for each layer
    for idx, layer in enumerate(empty_eqx_model.model.layers):
        empty_eqx_model = copy_layer_weights(pytorch_model, empty_eqx_model, layer, idx)

    # Copy main model weights
    for weight_path in MAIN_MODEL_WEIGHT_PATHS:
        empty_eqx_model = copy_array_via_attribute_path(pytorch_model, empty_eqx_model, weight_path)

    return empty_eqx_model


def core_convert_to_equinox(pytorch_model):
    """ Converts a loaded pytorch model to equinox model """

    eqx_cgf = get_eqx_config_from_pytorch_model(pytorch_model)
    eqx_model_after_conversion = LlamaForCausalLM(eqx_cgf)
    eqx_model_after_conversion = copy_llama_weights_from_pytorch_to_equinox(pytorch_model, eqx_model_after_conversion)
    # eqx_model = copy_weights_original_way(eqx_model, pytorch_model)
    return eqx_model_after_conversion, eqx_cgf


def load_pytorch_model_and_convert_to_equinox(huggingface_model_name):
    # Load the PyTorch model
    tokenizer, pytorch_model = mp.load_pytorch_llama_model_from_hf(huggingface_model_name)

    # Convert the PyTorch model to Equinox
    eqx_model, eqx_config = core_convert_to_equinox(pytorch_model)

    return eqx_model, eqx_config, tokenizer, pytorch_model


def test_pytorch_to_eqx_conversion(eqx_model, eqx_config, tokenizer, pytorch_model):
    # Test the conversion by comparing outputs
    input_text = "Hello, world!"
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids
    position_ids = torch.arange(input_ids.shape[1])[None, :]

    # PyTorch forward pass
    with torch.no_grad():
        hf_output = pytorch_model(input_ids, position_ids=position_ids).logits

    # JAX forward pass
    eqx_output = eqx_model(jnp.array(input_ids), position_ids=jnp.array(position_ids))

    # Compare outputs
    np.testing.assert_allclose(hf_output.detach().numpy(), eqx_output, rtol=0.1, atol=0.01)
    print("After converting: PyTorch and JAX/Equinox outputs match within tolerance.")

    return eqx_model, eqx_config, input_ids, position_ids, eqx_output


def test_eqx_save_and_reload(eqx_full_dir_path, eqx_model, eqx_config, input_ids, position_ids, prior_eqx_output):
    # Save and reload model
    model_filename = "config_and_weights.eqx"
    mp.save_equinox_model(eqx_full_dir_path + "/" + model_filename, eqx_config, eqx_model)

    # Reloaded JAX
    eqx_reloaded_model = mp.load_equinox_model(eqx_full_dir_path + "/" + model_filename)
    eqx_reloaded_output = eqx_reloaded_model(jnp.array(input_ids), position_ids=jnp.array(position_ids))

    # Compare outputs
    np.testing.assert_allclose(prior_eqx_output, eqx_reloaded_output, rtol=0.1, atol=0.01)
    print("After saving and reloading: outputs of original and reloaded JAX/Equinox match within tolerance.")


if __name__ == '__main__':
    model_name = "Llama-3.2-1B"
    huggingface_model_name = f"meta-llama/{model_name}"
    eqx_base_dir_path = "/scratch/core/artur/model_cache/models/equinox"
    eqx_full_dir_path = f"{eqx_base_dir_path}/{model_name}"

    eqx_model, eqx_config, tokenizer, pytorch_model = (
        load_pytorch_model_and_convert_to_equinox(huggingface_model_name))
    eqx_model, eqx_config, input_ids, position_ids, prior_eqx_output = (
        test_pytorch_to_eqx_conversion(eqx_model, eqx_config, tokenizer, pytorch_model))
    test_eqx_save_and_reload(eqx_full_dir_path, eqx_model, eqx_config, input_ids, position_ids, prior_eqx_output)
