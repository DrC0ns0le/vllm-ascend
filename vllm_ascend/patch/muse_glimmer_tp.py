# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""BF16 Glimmer projections with a complete dot product on each TP rank."""

import torch
from torch import nn
from torch.nn import functional as F
from vllm.distributed import get_tensor_model_parallel_world_size, tensor_model_parallel_all_gather
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.utils import set_weight_attrs

from vllm_ascend.ascend_config import get_ascend_config


class FullKProjection(nn.Module):
    """Shard output channels so no intermediate partial sum is rounded to BF16."""

    def __init__(self, layer: RowParallelLinear):
        super().__init__()
        self.rank = layer.tp_rank
        self.size = layer.tp_size
        if layer.output_size % self.size or self.size != get_tensor_model_parallel_world_size():
            raise ValueError("Full-K projection requires evenly divided outputs and the standard TP group")
        if (
            layer.weight.dtype != torch.bfloat16
            or not layer.input_is_parallel
            or not layer.reduce_results
            or layer.skip_bias_add
        ):
            raise ValueError("Full-K projection requires a standard BF16 row-parallel projection")
        rows = layer.output_size // self.size
        self.weight = nn.Parameter(layer.weight.new_empty((rows, layer.input_size)), requires_grad=False)
        set_weight_attrs(self.weight, {"weight_loader": self.weight_loader, "output_dim": 0})
        self.bias = None
        if layer.bias is not None:
            self.bias = nn.Parameter(layer.bias.new_empty((rows,)), requires_grad=False)
            set_weight_attrs(self.bias, {"weight_loader": self.weight_loader, "output_dim": 0})

    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        rows = param.shape[0]
        if loaded_weight.shape != (rows * self.size, *param.shape[1:]):
            raise ValueError(f"Expected a full projection checkpoint tensor, got {loaded_weight.shape}")
        param.copy_(loaded_weight.narrow(0, self.rank * rows, rows))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        inputs = tensor_model_parallel_all_gather(x.contiguous(), dim=-1)
        local = F.linear(inputs, self.weight, self.bias)
        return tensor_model_parallel_all_gather(local, dim=-1), None


def install_full_k_projections(model: nn.Module) -> None:
    """Replace only sharded output and MLP contractions before checkpoint loading."""
    if not get_ascend_config().enable_full_k_projections:
        return
    for parent in model.modules():
        for name in ("o_proj", "down_proj"):
            layer = getattr(parent, name, None)
            if isinstance(layer, RowParallelLinear) and layer.tp_size > 1:
                setattr(parent, name, FullKProjection(layer))
