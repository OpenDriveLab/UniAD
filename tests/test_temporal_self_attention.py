import pytest
import torch

from projects.mmdet3d_plugin.uniad.modules.temporal_self_attention import (
    TemporalSelfAttention,
)


@pytest.mark.parametrize(
    "batch_first, has_history",
    [(True, True), (True, False), (False, True)],
)
def test_temporal_attention_batch_independence(batch_first, has_history):
    attention = TemporalSelfAttention(
        embed_dims=2,
        num_heads=1,
        num_levels=1,
        num_points=1,
        dropout=0,
        batch_first=batch_first,
    )
    with torch.no_grad():
        attention.value_proj.weight.copy_(torch.eye(2))
        attention.output_proj.weight.copy_(torch.eye(2))
        attention.sampling_offsets.bias.zero_()
        # Make each queue entry's horizontal offset depend on its history.
        attention.sampling_offsets.weight[[0, 2], 0] = 0.025

    query = torch.tensor([
        [[2.0, 0.0], [7.0, 0.0]],
        [[10.0, 0.0], [24.0, 0.0]],
    ])
    history = torch.tensor([
        [[1.0, 0.0], [5.0, 0.0]],
        [[6.0, 0.0], [11.0, 0.0]],
    ])
    reference = torch.tensor([[[[0.25, 0.5]], [[0.75, 0.5]]]])
    spatial_shapes = torch.tensor([[1, 2]])

    def run(current, previous):
        values = None
        if has_history:
            values = torch.stack([previous, current], dim=1).flatten(0, 1)
        repeated_reference = reference.repeat(2 * len(current), 1, 1, 1)
        if not batch_first:
            current = current.transpose(0, 1)
            values = values.transpose(0, 1)
        return attention(
            current,
            value=values,
            reference_points=repeated_reference,
            spatial_shapes=spatial_shapes,
        )

    with torch.no_grad():
        batch_dim = 0 if batch_first else 1
        expected = torch.cat(
            [
                run(q.unsqueeze(0), h.unsqueeze(0))
                for q, h in zip(query, history)
            ],
            dim=batch_dim,
        )
        torch.testing.assert_close(run(query, history), expected)
        torch.testing.assert_close(
            run(query.flip(0), history.flip(0)),
            expected.flip(batch_dim),
        )
