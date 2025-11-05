# Artur Andrzejak, March 2025
# Setting up the environment for JAX, must be done before importing JAX

import os

# os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
# Use cpu only for conversion
os.environ["JAX_PLATFORMS"] = "cpu"
# JAX don't pre-allocate memory
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "platform"