# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest

from tests.e2e.conftest import wait_until_npu_memory_free
from tests.e2e.pull_request.muse_glimmer_utils import MODEL, check_serve_modes


@pytest.mark.e2e_model(MODEL)
@pytest.mark.e2e_coverage(
    arch="dense",
    feature="multimodal",
    parallel="TP",
    deploy="pd_mix",
    hardware="A3",
    quantization="BF16",
    graph_mode="full_decode_only",
)
@wait_until_npu_memory_free()
def test_muse_glimmer_eager_and_decode_graph(capfd):
    check_serve_modes(capfd, tp_size=2)
