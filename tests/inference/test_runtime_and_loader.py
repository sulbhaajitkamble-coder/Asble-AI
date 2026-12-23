"""Checkpoint save/load safeguards and the inference runtime (random weights only).

Checkpoints here are written by the tests themselves from randomly initialized models into
pytest's temporary directories.  Nothing is downloaded and no pretrained weights exist.
"""

from __future__ import annotations

import json
import pathlib

import pytest

torch = pytest.importorskip("torch")

from foundation_model.architecture.model.language_model import FoundationLM  # noqa: E402
from foundation_model.conversation.messages import Message  # noqa: E402
from foundation_model.core.config import load_model_config  # noqa: E402
from foundation_model.core.errors import (  # noqa: E402
    CheckpointError,
    ModelNotLoadedError,
    ResourceLimitError,
    UnsafeOperationError,
)
from foundation_model.core.metadata import WeightsStatus  # noqa: E402
from foundation_model.generation.config import GenerationConfig  # noqa: E402
from foundation_model.runtime.inference import NOT_LOADED_MESSAGE, InferenceRuntime  # noqa: E402
from foundation_model.runtime.model_loader import (  # noqa: E402
    ensure_local_path,
    load_checkpoint,
    read_checkpoint_metadata,
    save_checkpoint,
)
from foundation_model.tokenizer.tokenizer_registry import load_tokenizer  # noqa: E402

GREEDY = GenerationConfig(max_new_tokens=6, do_sample=False, stop_on_eos=False)


@pytest.fixture
def saved(tmp_path: pathlib.Path) -> tuple[FoundationLM, pathlib.Path]:
    model = FoundationLM(load_model_config("debug"), seed=0).eval()
    directory = tmp_path / "ckpt"
    save_checkpoint(model, directory, tokenizer=load_tokenizer("byte_level"), notes="unit-test checkpoint")
    return model, directory


def _logits(model: FoundationLM) -> torch.Tensor:
    ids = torch.arange(1, 13).unsqueeze(0) + 64
    with torch.no_grad():
        return model(ids).logits


# --------------------------------------------------------------------------- checkpoints
def test_checkpoint_round_trip_preserves_weights_and_random_label(saved) -> None:
    model, directory = saved
    config, metadata = read_checkpoint_metadata(directory)
    assert metadata.weights_status == "random_init" and config.sha256() == model.config.sha256()
    loaded = load_checkpoint(directory)
    assert loaded.model.weights_status is WeightsStatus.RANDOM_INIT
    assert loaded.model.weights_warning
    assert not any(p.is_meta for p in loaded.model.parameters())
    torch.testing.assert_close(_logits(loaded.model), _logits(model), rtol=0, atol=0)
    assert loaded.tokenizer is not None
    assert loaded.tokenizer.fingerprint() == load_tokenizer("byte_level").fingerprint()
    assert loaded.describe()["weights_status"] == "random_init"
    half = load_checkpoint(directory, dtype="bfloat16")
    assert next(half.model.parameters()).dtype == torch.bfloat16


def test_tampered_weights_are_detected(saved) -> None:
    _, directory = saved
    weights = directory / "model.pt"
    data = bytearray(weights.read_bytes())
    data[len(data) // 2] ^= 0xFF
    weights.write_bytes(bytes(data))
    with pytest.raises(CheckpointError, match="hash mismatch"):
        load_checkpoint(directory)


def test_config_and_weights_path_tampering_is_detected(saved) -> None:
    _, directory = saved
    meta_path = directory / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["weights_file"] = "../model.pt"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(CheckpointError, match="outside the checkpoint"):
        load_checkpoint(directory)

    config_path = directory / "config.yaml"
    config_path.write_text(config_path.read_text().replace("hidden_size: 128", "hidden_size: 256"))
    with pytest.raises(CheckpointError, match="does not match"):
        read_checkpoint_metadata(directory)


def test_a_trained_label_without_a_training_record_is_not_believed(saved) -> None:
    """Editing metadata.json cannot turn random weights into a 'trained' model."""
    _, directory = saved
    meta_path = directory / "metadata.json"
    meta = json.loads(meta_path.read_text())
    assert meta["weights_status"] == "random_init"
    meta["weights_status"] = "trained"
    meta_path.write_text(json.dumps(meta))
    loaded = load_checkpoint(directory)
    assert loaded.metadata.status is WeightsStatus.UNKNOWN
    assert loaded.model.weights_status is WeightsStatus.UNKNOWN
    assert "without a training record" in loaded.metadata.notes
    runtime = InferenceRuntime.from_checkpoint(directory)
    assert not runtime.status().weights_trained and "UNVERIFIED" in (runtime.status().warning or "")


def test_pickled_code_in_a_weights_file_is_never_executed(tmp_path: pathlib.Path, saved) -> None:
    """Even with a matching hash, weights are unpickled with ``weights_only=True``."""
    from foundation_model.core.config import sha256_file

    _, directory = saved
    marker = tmp_path / "payload-ran"

    class Payload:
        def __reduce__(self):  # type: ignore[no-untyped-def]
            return (pathlib.Path.touch, (marker,))

    torch.save({"model.embed_tokens.embedding.weight": Payload()}, directory / "model.pt")
    meta_path = directory / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["weights_sha256"] = sha256_file(directory / "model.pt")  # an attacker controls both files
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(CheckpointError, match="could not read"):
        load_checkpoint(directory)
    assert not marker.exists()


def test_saving_guards(tmp_path: pathlib.Path, saved) -> None:
    model, directory = saved
    with pytest.raises(CheckpointError, match="not empty"):
        save_checkpoint(model, directory)
    with pytest.raises(CheckpointError, match="training record"):
        save_checkpoint(model, tmp_path / "claims-trained", weights_status=WeightsStatus.TRAINED)
    with pytest.raises(CheckpointError):
        load_checkpoint(tmp_path / "does-not-exist")


@pytest.mark.parametrize("location", [
    "https://example.com/model", "http://localhost/model", "s3://bucket/model", "hf:org/model", "hub:org/model",
])
def test_remote_locations_are_never_fetched(location: str) -> None:
    with pytest.raises(UnsafeOperationError, match="never downloaded"):
        ensure_local_path(location)
    with pytest.raises(UnsafeOperationError):
        load_checkpoint(location)


def test_oversized_checkpoint_config_is_refused_before_reading_weights(tmp_path: pathlib.Path, saved) -> None:
    _, directory = saved
    big = load_model_config("scalable")
    big.save_yaml(directory / "config.yaml")
    meta_path = directory / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta["model_config_sha256"] = big.sha256()
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(ResourceLimitError, match="Refusing to allocate"):
        load_checkpoint(directory)


# --------------------------------------------------------------------------- runtime
def test_runtime_without_a_model_refuses_generation() -> None:
    runtime = InferenceRuntime.without_model(load_tokenizer("byte_level"))
    status = runtime.status()
    assert not status.model_loaded and status.warning == NOT_LOADED_MESSAGE
    assert runtime.detokenize(runtime.tokenize("abc"), skip_special=True) == "abc"
    with pytest.raises(ModelNotLoadedError):
        runtime.complete(["hi"], GREEDY)


def test_random_init_runtime_labels_every_output() -> None:
    runtime = InferenceRuntime.random_init("debug", seed=0)
    status = runtime.status()
    assert status.model_loaded and status.weights_status == "random_init" and not status.weights_trained
    assert status.warning and "random" in status.warning.lower()

    (completion,) = runtime.complete(["Hello"], GREEDY)
    assert completion.weights_status == "random_init" and completion.warning
    assert completion.completion_tokens == 6

    chat = runtime.chat([Message("user", "Hi there")], GREEDY)
    assert chat.message.role == "assistant" and chat.warning
    assert chat.generation.weights_status == "random_init"

    chunks = list(runtime.stream_completion("Hello", GREEDY))
    assert chunks[0].warning and chunks[-1].finish_reason == "length"
    assert "".join(c.text for c in chunks) == completion.text


def test_runtime_from_checkpoint_matches_the_saved_model(saved) -> None:
    _, directory = saved
    runtime = InferenceRuntime.from_checkpoint(directory)
    assert runtime.status().weights_status == "random_init"
    reference = InferenceRuntime.random_init("debug", seed=0)
    assert runtime.complete(["abc"], GREEDY)[0].token_ids == reference.complete(["abc"], GREEDY)[0].token_ids


def test_random_init_refuses_large_profiles() -> None:
    with pytest.raises(ResourceLimitError):
        InferenceRuntime.random_init("scalable")
