#!/usr/bin/env python3
"""Run a script on CPU although the upstream U-RNN decoder calls .cuda() (tests only).

    CUDA_VISIBLE_DEVICES= python tests/cpu_shim_run.py scripts/train_stockbridge_urnn_mse.py [args...]

The deepest upstream decoder ConvGRU builds its zero input with
torch.zeros(...).cuda(); with CUDA hidden this makes Tensor.cuda a no-op so the
model runs on CPU (deterministic, no 6 GB limit). Nothing else is changed.
"""
import runpy
import sys

import torch

if torch.cuda.is_available():
    sys.exit("hide the GPU first: CUDA_VISIBLE_DEVICES=")
torch.Tensor.cuda = lambda self, *args, **kwargs: self
script, sys.argv = sys.argv[1], sys.argv[1:]
runpy.run_path(script, run_name="__main__")
