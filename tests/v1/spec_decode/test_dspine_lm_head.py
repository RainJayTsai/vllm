# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.models.qwen3_dspine import (
    _successor_rows,
    prepare_dspine_lm_head,
)

VOCAB, HIDDEN = 96, 40
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def _head(weight, weight_scale=None, tp_size=1):
    head = SimpleNamespace(
        weight=weight, tp_size=tp_size, num_embeddings_per_partition=VOCAB
    )
    if weight_scale is not None:
        head.weight_scale = weight_scale
    return head


def _reference_and_ids():
    torch.manual_seed(0)
    reference = torch.randn(VOCAB, HIDDEN, dtype=torch.bfloat16)
    ids = torch.randint(0, VOCAB, (2, 3, 5))
    return reference, ids


def _channel_fp8(reference):
    scale = reference.float().abs().amax(dim=1, keepdim=True) / FP8_MAX
    weight = (reference.float() / scale).to(torch.float8_e4m3fn)
    return weight, scale


@pytest.mark.parametrize("transposed", [True, False])
def test_fp8_channel_head_rows_match_bf16(transposed: bool):
    reference, ids = _reference_and_ids()
    weight, scale = _channel_fp8(reference)
    # After loading, compressed-tensors stores the weight as (hidden, vocab).
    head = _head(weight.t() if transposed else weight, scale)

    prepare_dspine_lm_head(head)
    rows = _successor_rows(head, ids)

    expected = reference.float()[ids]
    assert rows.shape == expected.shape
    torch.testing.assert_close(rows, expected, rtol=0.07, atol=1e-3)


def test_bf16_head_is_unchanged():
    reference, ids = _reference_and_ids()
    head = _head(reference)

    prepare_dspine_lm_head(head)

    assert not hasattr(head, "dspine_rows")
    assert torch.equal(_successor_rows(head, ids), reference[ids].float())


@pytest.mark.parametrize(
    "head",
    [
        # Per-tensor scale.
        _head(torch.zeros(HIDDEN, VOCAB, dtype=torch.float8_e4m3fn), torch.ones(1)),
        # Missing scale.
        _head(torch.zeros(HIDDEN, VOCAB, dtype=torch.float8_e4m3fn)),
        # Packed 4-bit weights.
        _head(torch.zeros(VOCAB, HIDDEN // 2, dtype=torch.uint8), torch.ones(VOCAB)),
        # Tensor parallel.
        _head(
            torch.zeros(HIDDEN, VOCAB, dtype=torch.float8_e4m3fn),
            torch.ones(VOCAB),
            tp_size=2,
        ),
    ],
)
def test_unsupported_heads_raise(head):
    with pytest.raises(ValueError, match="DSpine"):
        prepare_dspine_lm_head(head)
