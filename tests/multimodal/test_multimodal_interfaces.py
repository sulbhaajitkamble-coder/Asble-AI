"""Multimodal extension points (INTERFACE ONLY): the model is text-only.

These tests check the tensor plumbing for a *future* encoder on synthetic tensors and that
the placeholder encoder refuses.  No encoder exists and nothing here understands images.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from foundation_model.core.errors import ShapeError  # noqa: E402
from foundation_model.multimodal import (  # noqa: E402
    MODALITIES,
    PLACEHOLDER_TOKENS,
    ModalityInput,
    MultimodalProjector,
    UnavailableEncoder,
    splice_modality_embeddings,
)
from foundation_model.tokenizer import ByteLevelTokenizer  # noqa: E402


def test_projector_maps_encoder_features_to_the_hidden_size() -> None:
    projector = MultimodalProjector(encoder_dim=24, hidden_size=16)
    out = projector(torch.randn(3, 5, 24))
    assert out.shape == (3, 5, 16)
    with pytest.raises(ShapeError):
        projector(torch.randn(3, 5, 23))


def test_splice_replaces_only_placeholder_positions_in_order() -> None:
    text = torch.zeros(2, 4, 3)
    mask = torch.tensor([[False, True, False, True], [True, False, False, False]])
    features = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    out = splice_modality_embeddings(text, mask, features)
    assert torch.equal(out[0, 1], features[0]) and torch.equal(out[0, 3], features[1])
    assert torch.equal(out[1, 0], features[2])
    assert torch.equal(out[~mask], torch.zeros(5, 3))
    assert torch.equal(text, torch.zeros(2, 4, 3))  # the input is not modified
    with pytest.raises(ShapeError):
        splice_modality_embeddings(text, mask, features[:2])


def test_no_encoder_exists_and_placeholders_are_reserved() -> None:
    for modality in MODALITIES:
        encoder = UnavailableEncoder(modality)
        with pytest.raises(NotImplementedError, match="text-only"):
            encoder.encode([ModalityInput(modality, b"")])
    tokenizer = ByteLevelTokenizer()
    for name in PLACEHOLDER_TOKENS.values():
        assert tokenizer.is_special(tokenizer.special_id(name))
