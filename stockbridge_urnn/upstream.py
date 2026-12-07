"""Upstream U-RNN pieces used by the robustness flags, without re-writing them.

Classes that live in importable modules (``WMSELoss``, ``FocalBCE_and_WMSE``)
are imported directly. Functions that live in the upstream ``code/main.py``
(``WarmUpCosineAnneal``, ``classify_outputs``, ``accumulate_predictions``) are
extracted verbatim from its source with ``ast`` and executed in a small
namespace: importing ``main.py`` itself would pull in wandb, GitPython, tqdm
and the upstream test script, none of which these functions use. The
sha256 of each extracted function source is returned so it can be recorded.

The upstream repository (``~/flood/01_repositories/U-RNN``) is never modified.
"""

from __future__ import annotations

import ast
import hashlib
import math
from pathlib import Path

import numpy as np
import torch
from torch.optim import lr_scheduler

U_RNN_ROOT = Path.home() / "flood/01_repositories/U-RNN"
U_RNN_CODE = U_RNN_ROOT / "code"
UPSTREAM_MAIN = U_RNN_CODE / "main.py"


def extract_main_functions(names, main_path: Path = UPSTREAM_MAIN):
    """Return ({name: function}, {name: sha256 of its source}) taken from upstream main.py."""
    source = Path(main_path).read_text()
    tree = ast.parse(source)
    wanted = set(names)
    found = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in wanted:
            found[node.name] = ast.get_source_segment(source, node)
    missing = wanted - set(found)
    if missing:
        raise RuntimeError(f"functions not found in {main_path}: {sorted(missing)}")
    namespace = {"math": math, "np": np, "torch": torch, "lr_scheduler": lr_scheduler}
    for name in names:
        exec(compile(found[name], f"{main_path}::{name}", "exec"), namespace)
    funcs = {name: namespace[name] for name in names}
    shas = {name: hashlib.sha256(found[name].encode()).hexdigest() for name in names}
    return funcs, shas


def warmup_cosine_anneal(optimizer, warm_up_iter, T_max, lr_max, lr_min):
    """Upstream ``main.WarmUpCosineAnneal`` (LambdaLR stepped once per epoch)."""
    funcs, _ = extract_main_functions(["WarmUpCosineAnneal"])
    return funcs["WarmUpCosineAnneal"](optimizer, warm_up_iter, T_max, lr_max, lr_min)


def upstream_wmse_class():
    from src.lib.model.networks.losses import WMSELoss

    return WMSELoss


def make_wmse(wet_threshold_norm: float = 0.0):
    """Upstream ``WMSELoss`` (factor 20 on wet cells, reduction 'mean').

    wet_threshold_norm = 0 returns the upstream class unchanged (wet = target > 0).
    Otherwise a subclass whose only change is the wet/dry split
    (wet = target > threshold, dry = target <= threshold, threshold in normalised units).
    """
    WMSELoss = upstream_wmse_class()
    if wet_threshold_norm == 0.0:
        return WMSELoss(reduction="mean")

    class ThresholdWMSELoss(WMSELoss):
        def __init__(self, threshold, reduction="mean"):
            super().__init__(reduction=reduction)
            self.threshold = float(threshold)

        def cal_mask(self, inputs, targets):
            flood_mask = targets.gt(self.threshold)
            unflood_mask = targets.le(self.threshold)
            return (
                torch.masked_select(inputs, flood_mask),
                torch.masked_select(targets, flood_mask),
                torch.masked_select(inputs, unflood_mask),
                torch.masked_select(targets, unflood_mask),
            )

    return ThresholdWMSELoss(wet_threshold_norm, reduction="mean")
