# (c) Artur Andrzejak, May 2025
# Routines for saving and loading models

import jax_environment # noqa: F401
import json
import torch
import equinox as eqx
from transformers import AutoTokenizer, LlamaForCausalLM as HFLlamaForCausalLM
from llama_model_eqx import LlamaForCausalLM, LlamaConfig


def load_pytorch_llama_model_from_hf(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = HFLlamaForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32)
    model.eval()
    return tokenizer, model


def save_equinox_model(filename, hyperparams, model):
    with open(filename, "wb") as f:
        hyperparam_str = json.dumps(hyperparams.to_json_string())
        f.write((hyperparam_str + "\n").encode())
        eqx.tree_serialise_leaves(f, model)


def load_equinox_model(filename):
    with open(filename, "rb") as f:
        eqx_config_as_json_str = json.loads(f.readline().decode())
        eqx_config = LlamaConfig.from_json_string(eqx_config_as_json_str)
        eqx_model = LlamaForCausalLM(eqx_config)
        return eqx.tree_deserialise_leaves(f, eqx_model)
