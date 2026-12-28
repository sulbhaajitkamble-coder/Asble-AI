"""The reviewed list of open models that ``asble`` can download, convert and run.

Every entry was reviewed before it was added (see ``docs/CLI_DESIGN.md``, "Model catalog"):

* **Licence**: stated by the publisher (Hugging Face model card metadata) and checked against
  the repository's licence file where it has one; no entry is gated or non-commercial.
* **Architecture**: the pinned ``config.json`` and the safetensors **header** of every weight
  file (tensor names, dtypes and shapes, fetched with HTTP range requests, without the weights)
  pass :func:`foundation_model.interop.hf_import.check_headers`.
* **Chat format**: read from the publisher's ``tokenizer_config.json`` and reproduced token for
  token by this engine's templates (``tests/interop/test_chat_formats.py``).
* **Files**: one revision (a commit hash); every file the importer reads, with its size and
  SHA-256 (weight files: their published LFS SHA-256; small files: downloaded and hashed).

``weights_bytes`` is the size of the converted weights at each precision, computed from the
headers (int4 uses groups of 64), not measured on downloaded weights.  ``sampling`` holds the
publisher's recommended settings (``generation_config.json`` or the model card).

Nothing here downloads anything: :mod:`foundation_model.app.pull` does, and only after the
user says yes.
"""

from __future__ import annotations

import difflib
import os
import urllib.parse
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from foundation_model.interop.base_model import EXPECTED_IMPORT, PinnedFile

__all__ = ["ADAPTERS_DIR", "CATALOG", "HF", "KINDS", "PRECISIONS", "RUN_002_ADAPTER", "CatalogError", "CatalogModel", "PinnedAdapter", "by_source", "find", "hf_endpoint", "names_and_aliases", "of_kind", "resolve"]

PRECISIONS = ("bf16", "int8", "int4")
KINDS = ("chat", "code", "reasoning")
HF = "https://huggingface.co"
_f = PinnedFile
_BASE_IMPORT = dict(EXPECTED_IMPORT)  # the pinned result of the first, verified import of `medium`
# The system prompt each publisher's chat template inserts when a conversation has none
# (copied from the pinned tokenizer_config.json files; Qwen3 and DeepSeek-R1 insert none).
_QWEN25_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
_SMOLLM2_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"


class CatalogError(KeyError):
    """No catalog model has that name or alias."""

    def __str__(self) -> str:  # KeyError would quote the message
        return str(self.args[0]) if self.args else "unknown model"


def hf_endpoint() -> str:
    """Where model files are downloaded from: huggingface.co, or the mirror that ``HF_ENDPOINT``
    names (the variable Hugging Face's own tools read).  Whichever host serves a file, it is
    checked against the SHA-256 pinned in this catalog before it is used."""
    value = os.environ.get("HF_ENDPOINT", "").strip().rstrip("/")
    if not value:
        return HF
    parsed = urllib.parse.urlparse(value)
    loopback = parsed.hostname in ("localhost", "127.0.0.1", "::1")
    if not parsed.hostname or not (parsed.scheme == "https" or (parsed.scheme == "http" and loopback)):
        raise CatalogError(f"HF_ENDPOINT must be an https:// address, not {value!r}")
    return value


ADAPTERS_DIR = "adapters"  # ASBLE_HOME/adapters/<model>: one folder for each model's adapter


@dataclass(frozen=True)
class PinnedAdapter:
    """A LoRA adapter that this project fine-tuned for one catalog model and published.

    Its files are on a branch of the project's own GitHub repository and are fetched from one
    pinned commit; each must match its size and SHA-256.  It was trained on the converted bf16
    weights (``base_weights_sha256``) and applies to them, or to an int8 or int4 copy imported from
    the same pinned source, which runs it on approximated weights; the engine checks the base again
    when it loads it.

    ``folder`` is where it is installed, relative to ``ASBLE_HOME``: ``adapter`` for the Run 2
    adapter (where the installers put it), ``adapters/<model>`` for adapters published after it, so
    that each model keeps its own.

    ``gate`` is the release gate it passed (``configs/evaluation/gates/<run>.yaml``), whose saved
    verdict is in ``docs/evidence/gates``: the test suite refuses a catalog adapter whose gate has
    no passing verdict (see ``evaluation.gate.release_problems``).  Only the Run 2 adapter, published
    before gates existed, names none.
    """

    name: str
    title: str
    repo: str
    branch: str
    commit: str
    files: tuple[PinnedFile, ...]
    base_weights_sha256: str
    trained_by: str
    summary: str
    report: str  # where its evaluation is written up (a path in this repository)
    license: str = "Apache-2.0"
    folder: str = "adapter"
    gate: str = ""

    def __post_init__(self) -> None:
        parts = self.folder.split("/")
        plain = len(parts) == 2 and parts[0] == ADAPTERS_DIR and parts[1] not in ("", ".", "..") \
            and not parts[1].startswith(".") and not parts[1].endswith(".partial") and "\\" not in parts[1]
        if self.folder != "adapter" and not plain:
            raise CatalogError(f"an adapter's folder is 'adapter' or '{ADAPTERS_DIR}/<model>', not {self.folder!r}")

    @property
    def url(self) -> str:
        return f"https://github.com/{self.repo}/tree/{self.branch}"

    def file_url(self, file_name: str) -> str:
        return f"https://raw.githubusercontent.com/{self.repo}/{self.commit}/{file_name}"

    @property
    def download_bytes(self) -> int:
        return sum(f.size for f in self.files)


# Run 2 (docs/RUN_002_REPORT.md): the step-260 checkpoint, published with the owner's approval.
RUN_002_ADAPTER = PinnedAdapter(
    name="run-002-asble-lora-step_000000260",
    title="Asble Run 2 LoRA adapter (step 260)",
    repo="sulbhaajitkamble-coder/Asble-AI", branch="adapter-run-002",
    commit="e81e1dc5b66188324f1baf95f56930a5340bacb6",
    files=(
        PinnedFile("adapter_config.json", 4553, "a0d15301daf366a4e03fdf6e718402443b403a48ae5e6287db8936eee9fa8884"),
        PinnedFile("adapter.safetensors", 65626272, "4663d09d9794fd7a45b17f445678fba04109276d797c843fa5842aa0a95421f6"),
    ),
    base_weights_sha256=EXPECTED_IMPORT["weights_sha256"],
    trained_by="this project (Run 2, on a CPU)",
    summary="held-out synthetic tasks: direct answers 61.1% -> 70.7%, step by step 78.0% -> 93.3%; "
            "no drift on held-out general prompts",
    report="docs/RUN_002_REPORT.md",
)


@dataclass(frozen=True, eq=False)
class CatalogModel:
    name: str
    aliases: tuple[str, ...]
    repo: str
    revision: str
    publisher: str
    trained_by: str
    license: str
    license_url: str
    architecture: str
    profile: str
    thinking: str
    kind: str
    summary: str
    parameters: int
    context: int
    kv_bytes_per_token: int  # bf16 keys + values of every layer, for one token of context
    weights_bytes: dict[str, int]
    sampling: dict[str, float]
    files: tuple[PinnedFile, ...]
    sampling_no_think: dict[str, float] = field(default_factory=dict)
    system_prompt: bool = True  # DeepSeek recommends none: "all instructions ... within the user prompt"
    license_note: str = ""
    default_system: str | None = None  # what the publisher's template uses when there is no system prompt
    import_name: str | None = None  # the name recorded in the checkpoint (default: ``name``)
    max_seq_len: int | None = 32768  # the importer's limit; None keeps the publisher's own value
    expected_import: dict[str, str] | None = None  # pinned hashes of a verified bf16 import
    adapter: PinnedAdapter | None = None  # this project's published fine-tune for the bf16 copy

    @property
    def checkpoint_name(self) -> str:
        return self.import_name or self.name

    @property
    def title(self) -> str:
        return self.repo.split("/", 1)[1]

    @property
    def url(self) -> str:
        return f"{HF}/{self.repo}"

    def file_url(self, file_name: str) -> str:
        return f"{hf_endpoint()}/{self.repo}/resolve/{self.revision}/{file_name}"

    @property
    def download_bytes(self) -> int:
        return sum(f.size for f in self.files)

    @property
    def label(self) -> str:
        """``qwen3-4b (big)``."""
        return f"{self.name} ({', '.join(self.aliases)})" if self.aliases else self.name

    def chat_settings(self) -> dict[str, Any]:
        """What the converted checkpoint records about how to chat with it."""
        settings: dict[str, Any] = {"catalog_name": self.name, "thinking": self.thinking, "kind": self.kind,
                                    "system_prompt": self.system_prompt, "sampling": dict(self.sampling)}
        if self.sampling_no_think:
            settings["sampling_no_think"] = dict(self.sampling_no_think)
        if self.default_system is not None:
            settings["default_system"] = self.default_system
        return settings


CATALOG: tuple[CatalogModel, ...] = (
    CatalogModel(
        name="qwen2.5-0.5b", aliases=('small',), repo="Qwen/Qwen2.5-0.5B-Instruct",
        revision="7ae557604adf67be50417f59c2c2f167def9a775",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen2", profile="qwen2", thinking="none", kind="chat",
        default_system=_QWEN25_SYSTEM,
        summary="Smallest Qwen chat model: quick on any computer, for simple questions.",
        parameters=494054272, context=32768, kv_bytes_per_token=12288,
        weights_bytes={"bf16": 988108544, "int8": 630890240, "int4": 473732864},
        sampling={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'repetition_penalty': 1.1},
        files=(
            _f("config.json", 659, "18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"),
            _f("tokenizer.json", 7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors", 988097824, "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"),
        ),
    ),
    CatalogModel(
        name="qwen2.5-1.5b", aliases=('medium',), repo="Qwen/Qwen2.5-1.5B-Instruct",
        revision="989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen2", profile="qwen2", thinking="none", kind="chat",
        default_system=_QWEN25_SYSTEM,
        summary="Everyday chat; the model Asble's installers set up first.",
        parameters=1543757312, context=32768, kv_bytes_per_token=28672,
        weights_bytes={"bf16": 3087514624, "int8": 1778609152, "int4": 1204108288},
        sampling={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'repetition_penalty': 1.1},
        import_name="qwen2.5-1.5b-instruct", max_seq_len=None, expected_import=_BASE_IMPORT,
        adapter=RUN_002_ADAPTER,
        files=(
            _f("config.json", 660, "98d2ff8cc47488d08a2b0b3acf4eb99ef210779b42bd48605f6b8e36acdbf670"),
            _f("tokenizer.json", 7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors", 3087467144, "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"),
        ),
    ),
    CatalogModel(
        name="qwen3-4b", aliases=('big',), repo="Qwen/Qwen3-4B-Instruct-2507",
        revision="cdbee75f17c01a7cc42f958dc650907174af0554",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen3", profile="qwen3", thinking="none", kind="chat",
        summary="Larger Qwen3 chat model (2507 update) for harder questions.",
        parameters=4022468096, context=32768, kv_bytes_per_token=147456,
        weights_bytes={"bf16": 8044936192, "int8": 4413832192, "int4": 2822044672},
        sampling={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20},
        files=(
            _f("config.json", 727, "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba"),
            _f("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors.index.json", 32819, "d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c"),
            _f("model-00001-of-00003.safetensors", 3957900840, "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6"),
            _f("model-00002-of-00003.safetensors", 3987450520, "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1"),
            _f("model-00003-of-00003.safetensors", 99630640, "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d"),
        ),
    ),
    CatalogModel(
        name="qwen2.5-7b", aliases=('huge',), repo="Qwen/Qwen2.5-7B-Instruct",
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen2", profile="qwen2", thinking="none", kind="chat",
        default_system=_QWEN25_SYSTEM,
        summary="Largest Qwen2.5 chat model in the catalog; slow on a CPU.",
        parameters=7615716864, context=32768, kv_bytes_per_token=57344,
        weights_bytes={"bf16": 15231433728, "int8": 8164233216, "int4": 5067897856},
        sampling={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'repetition_penalty': 1.05},
        files=(
            _f("config.json", 663, "7463bb0ea78315365e6c6b74de4e73bbcc8359dfb0c5a737584e077d42c0b03c"),
            _f("tokenizer.json", 7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors.index.json", 27752, "624bf7c47cd12468fdc16e38a47cf4f19e0415b859a223ba3c027eed2f0e1028"),
            _f("model-00001-of-00004.safetensors", 3945441440, "a1333e6293854747c481288ea83b348226af178dd565c49b6f9495ba1966aba7"),
            _f("model-00002-of-00004.safetensors", 3864726352, "f5d25a2772cb825164a2a2c0fb6d51a87e282abf21e4dd75bc5cfb3cd0ea6185"),
            _f("model-00003-of-00004.safetensors", 3864726424, "8efdec4c1bc12317ae1a38dc42b595ce777738a64deea3fcb8a0a91381bcdfd5"),
            _f("model-00004-of-00004.safetensors", 3556377672, "1a72d403cdf0c1ec3cb7f289f17b394a01e64394c2e9b3c0f94dbce3faf879bd"),
        ),
    ),
    CatalogModel(
        name="qwen2.5-coder-0.5b", aliases=('coder-small',), repo="Qwen/Qwen2.5-Coder-0.5B-Instruct",
        revision="ea3f2471cf1b1f0db85067f1ef93848e38e88c25",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen2", profile="qwen2", thinking="none", kind="code",
        default_system=_QWEN25_SYSTEM,
        summary="Smallest Qwen2.5-Coder: quick code help.",
        parameters=494054272, context=32768, kv_bytes_per_token=12288,
        weights_bytes={"bf16": 988108544, "int8": 630890240, "int4": 473732864},
        sampling={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'repetition_penalty': 1.05},
        files=(
            _f("config.json", 659, "b1e58593cd31852f7da5c2fc31ddf6135b9c066c0fd9177a4bbe95717083adff"),
            _f("tokenizer.json", 7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors", 988097824, "f9523886352217ded3aeeef552b381af79d568c6d49a4b9e423288cea56b0a44"),
        ),
    ),
    CatalogModel(
        name="qwen2.5-coder-1.5b", aliases=('coder',), repo="Qwen/Qwen2.5-Coder-1.5B-Instruct",
        revision="2e1fd397ee46e1388853d2af2c993145b0f1098a",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen2", profile="qwen2", thinking="none", kind="code",
        default_system=_QWEN25_SYSTEM,
        summary="Qwen2.5-Coder, tuned to write, explain and fix code.",
        parameters=1543757312, context=32768, kv_bytes_per_token=28672,
        weights_bytes={"bf16": 3087514624, "int8": 1778609152, "int4": 1204108288},
        sampling={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'repetition_penalty': 1.1},
        files=(
            _f("config.json", 660, "88f9a17863c05fb313515d2ff74b1098e0c35579f99068e32beda00618508ae0"),
            _f("tokenizer.json", 7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors", 3087467144, "c1b9b30e907950516ba3c646bdf570d8084c25a6410a0cdca80cf04b11bc13a8"),
        ),
    ),
    CatalogModel(
        name="qwen2.5-coder-7b", aliases=('coder-big',), repo="Qwen/Qwen2.5-Coder-7B-Instruct",
        revision="c03e6d358207e414f1eca0bb1891e29f1db0e242",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen2", profile="qwen2", thinking="none", kind="code",
        default_system=_QWEN25_SYSTEM,
        summary="Largest Qwen2.5-Coder in the catalog; slow on a CPU.",
        parameters=7615716864, context=32768, kv_bytes_per_token=57344,
        weights_bytes={"bf16": 15231433728, "int8": 8164233216, "int4": 5067897856},
        sampling={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20, 'repetition_penalty': 1.1},
        files=(
            _f("config.json", 663, "c0242402ad6a13b331ea320feea8c7e3776ffb7a4eff0757b9cd667e116d9a28"),
            _f("tokenizer.json", 7031645, "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors.index.json", 27752, "998a078123ffc97763690de7f2a677eb89168af5eaf8a5e12e6bc24d18e25bdb"),
            _f("model-00001-of-00004.safetensors", 4877660776, "0b6f069918b07c064cbba8ae4f00f529aa9bbf84b7cdfcb7fc2694a40f6aa8ef"),
            _f("model-00002-of-00004.safetensors", 4932751008, "c3d46733e7aa054ea7b063fbccd0a5a08446e7bd1814bef26936c5aa1331da62"),
            _f("model-00003-of-00004.safetensors", 4330865200, "9fe45dacee087385b3d2d6dd27a7413a8a56d95f145772facc148fa86fc73446"),
            _f("model-00004-of-00004.safetensors", 1089994880, "5aa6e5cbe642377fd441fb4e60e83cca96b2bcd9820e245b9ea06d94653f17f2"),
        ),
    ),
    CatalogModel(
        name="qwen3-0.6b", aliases=(), repo="Qwen/Qwen3-0.6B",
        revision="c1899de289a04d12100db370d81485cdf75e47ca",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen3", profile="qwen3", thinking="hybrid", kind="reasoning",
        summary="Tiny Qwen3 that can think step by step first (thinking on or off).",
        parameters=596049920, context=32768, kv_bytes_per_token=114688,
        weights_bytes={"bf16": 1192099840, "int8": 752386048, "int4": 559022080},
        sampling={'temperature': 0.6, 'top_p': 0.95, 'top_k': 20},
        sampling_no_think={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20},
        files=(
            _f("config.json", 726, "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd"),
            _f("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors", 1503300328, "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"),
        ),
    ),
    CatalogModel(
        name="qwen3-1.7b", aliases=('think',), repo="Qwen/Qwen3-1.7B",
        revision="70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen3", profile="qwen3", thinking="hybrid", kind="reasoning",
        summary="Qwen3 that thinks step by step before answering; /think off for quick replies.",
        parameters=1720574976, context=32768, kv_bytes_per_token=114688,
        weights_bytes={"bf16": 3441149952, "int8": 2033010688, "int4": 1415301120},
        sampling={'temperature': 0.6, 'top_p': 0.95, 'top_k': 20},
        sampling_no_think={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20},
        files=(
            _f("config.json", 726, "1ddb5b89ebc90dcb417a45c213d818577e65976454d29385c8f6140771d95197"),
            _f("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors.index.json", 25605, "0d660e94b165eb912669a5249dff44b83188c4777a07ddb9611fb78d91b0578d"),
            _f("model-00001-of-00002.safetensors", 3441185608, "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"),
            _f("model-00002-of-00002.safetensors", 622329984, "912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9"),
        ),
    ),
    CatalogModel(
        name="qwen3-4b-thinking", aliases=('think-big',), repo="Qwen/Qwen3-4B-Thinking-2507",
        revision="768f209d9ea81521153ed38c47d515654e938aea",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen3", profile="qwen3", thinking="always", kind="reasoning",
        summary="Qwen3 4B that always thinks step by step (Thinking-2507).",
        parameters=4022468096, context=32768, kv_bytes_per_token=147456,
        weights_bytes={"bf16": 8044936192, "int8": 4413832192, "int4": 2822044672},
        sampling={'temperature': 0.6, 'top_p': 0.95, 'top_k': 20},
        files=(
            _f("config.json", 727, "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba"),
            _f("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors.index.json", 32819, "d6c42883a895dfef5b0080ed2116a1bcd764f558406b98923d675978a1abf29c"),
            _f("model-00001-of-00003.safetensors", 3957900840, "98178c1cddbca8ad76102afdbf76e4df79b64b82377ad4dca34c755cac00571a"),
            _f("model-00002-of-00003.safetensors", 3987450520, "57b5bd1f667d420350f169342a90b50e5ffc2aa202ba1819da1af3367ff2261f"),
            _f("model-00003-of-00003.safetensors", 99630640, "e3cccb84e8926f3f18c334465639939a68af310b0729938fccc2de66a9a31953"),
        ),
    ),
    CatalogModel(
        name="qwen3-8b", aliases=(), repo="Qwen/Qwen3-8B",
        revision="b968826d9c46dd6066d109eabc6255188de91218",
        publisher="Qwen (Alibaba Cloud)", trained_by="the Qwen team (Alibaba Cloud)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="qwen3", profile="qwen3", thinking="hybrid", kind="reasoning",
        summary="Largest Qwen3 in the catalog (thinking on or off); slow on a CPU.",
        parameters=8190735360, context=32768, kv_bytes_per_token=147456,
        weights_bytes={"bf16": 16381470720, "int8": 8816478976, "int4": 5502330880},
        sampling={'temperature': 0.6, 'top_p': 0.95, 'top_k': 20},
        sampling_no_think={'temperature': 0.7, 'top_p': 0.8, 'top_k': 20},
        files=(
            _f("config.json", 728, "f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30"),
            _f("tokenizer.json", 11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
            _f("LICENSE", 11343, "832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e"),
            _f("model.safetensors.index.json", 32878, "f9fdbcb91c23971c13ec5d5f2573d2349e8f61f2f049371ec699281748fdb1bc"),
            _f("model-00001-of-00005.safetensors", 3996250744, "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f"),
            _f("model-00002-of-00005.safetensors", 3993160032, "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282"),
            _f("model-00003-of-00005.safetensors", 3959604768, "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836"),
            _f("model-00004-of-00005.safetensors", 3187841392, "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a"),
            _f("model-00005-of-00005.safetensors", 1244659840, "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff"),
        ),
    ),
    CatalogModel(
        name="deepseek-r1-1.5b", aliases=('r1',), repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        revision="ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562",
        publisher="DeepSeek", trained_by="DeepSeek (fine-tuned from Qwen2.5-Math-1.5B by the Qwen team)",
        license="MIT", license_url="https://opensource.org/license/mit",
        license_note="Derived from Qwen2.5-Math-1.5B, licensed under Apache-2.0.",
        architecture="qwen2", profile="deepseek-r1", thinking="always", kind="reasoning",
        summary="DeepSeek-R1 reasoning distilled into a small model, aimed at maths; always thinks first.",
        parameters=1777131008, context=32768, kv_bytes_per_token=28672,
        weights_bytes={"bf16": 3554262016, "int8": 2012286720, "int4": 1335380992},
        sampling={'temperature': 0.6, 'top_p': 0.95},
        system_prompt=False,
        files=(
            _f("config.json", 679, "37bd455e9679d2959536270fed49d25cc7c290a64f6e52abb97c71345a9cee41"),
            _f("tokenizer.json", 7031660, "88145e3c3249adc2546ede277e9819d6e405e19072456e4b521cbc724bd60773"),
            _f("LICENSE", 1064, "1c8f573e830ca9b3ebfeb7ace1823146e22b66f99ee223840e7637c9e745e1c7"),
            _f("model.safetensors", 3554214621, "58858233513d76b8703e72eed6ce16807b523328188e13329257fb9594462945"),
        ),
    ),
    CatalogModel(
        name="deepseek-r1-7b", aliases=('r1-big',), repo="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        revision="916b56a44061fd5cd7d6a8fb632557ed4f724f60",
        publisher="DeepSeek", trained_by="DeepSeek (fine-tuned from Qwen2.5-Math-7B by the Qwen team)",
        license="MIT", license_url="https://opensource.org/license/mit",
        license_note="Derived from Qwen2.5-Math-7B, licensed under Apache-2.0.",
        architecture="qwen2", profile="deepseek-r1", thinking="always", kind="reasoning",
        summary="Larger DeepSeek-R1 distilled model; always thinks first; slow on a CPU.",
        parameters=7615716864, context=32768, kv_bytes_per_token=57344,
        weights_bytes={"bf16": 15231433728, "int8": 8164233216, "int4": 5067897856},
        sampling={'temperature': 0.6, 'top_p': 0.95},
        system_prompt=False,
        files=(
            _f("config.json", 680, "8290d3c1e385e2616572eb6926f7e2745f901d1c13da95970326a8a73f6c379c"),
            _f("tokenizer.json", 7031660, "88145e3c3249adc2546ede277e9819d6e405e19072456e4b521cbc724bd60773"),
            _f("LICENSE", 1064, "1c8f573e830ca9b3ebfeb7ace1823146e22b66f99ee223840e7637c9e745e1c7"),
            _f("model.safetensors.index.json", 28090, "788266ec033788abcf34b2cb8fe156ce300ae05d94d3d54c60f2ecffd8927a1a"),
            _f("model-00001-of-000002.safetensors", 8606596466, "8b27be8d43b81d0cd19b3113ef88caf1a61c2fc602de77e3cce97aedcec184b4"),
            _f("model-00002-of-000002.safetensors", 6624675384, "1780a9502f56f592cb4d6262c8c76ca8ad36a86b0257e052c672d87f49707e80"),
        ),
    ),
    CatalogModel(
        name="smollm2-135m", aliases=('tiny',), repo="HuggingFaceTB/SmolLM2-135M-Instruct",
        revision="12fd25f77366fa6b3b4b768ec3050bf629380bac",
        publisher="Hugging Face", trained_by="Hugging Face (SmolLM team)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="llama", profile="smollm2", thinking="none", kind="chat",
        default_system=_SMOLLM2_SYSTEM,
        summary="Tiny Hugging Face model: very fast, very limited.",
        parameters=134515008, context=8192, kv_bytes_per_token=23040,
        weights_bytes={"bf16": 269030016, "int8": 163172736, "int4": 116413056},
        sampling={'temperature': 0.2, 'top_p': 0.9},
        files=(
            _f("config.json", 861, "8eb740e8bbe4cff95ea7b4588d17a2432deb16e8075bc5828ff7ba9be94d982a"),
            _f("tokenizer.json", 2104556, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
            _f("model.safetensors", 269060552, "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c"),
        ),
    ),
    CatalogModel(
        name="smollm2-360m", aliases=(), repo="HuggingFaceTB/SmolLM2-360M-Instruct",
        revision="a10cc1512eabd3dde888204e902eca88bddb4951",
        publisher="Hugging Face", trained_by="Hugging Face (SmolLM team)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="llama", profile="smollm2", thinking="none", kind="chat",
        default_system=_SMOLLM2_SYSTEM,
        summary="Small Hugging Face model for simple tasks.",
        parameters=361821120, context=8192, kv_bytes_per_token=40960,
        weights_bytes={"bf16": 723642240, "int8": 409622400, "int4": 271443840},
        sampling={'temperature': 0.2, 'top_p': 0.9},
        files=(
            _f("config.json", 846, "224f72354f10d617a359cc82ad15a3c96e866b9b2ffadb81997eeea9e88e22ee"),
            _f("tokenizer.json", 2104556, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
            _f("model.safetensors", 723674912, "e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e"),
        ),
    ),
    CatalogModel(
        name="smollm2-1.7b", aliases=('smol',), repo="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        revision="31b70e2e869a7173562077fd711b654946d38674",
        publisher="Hugging Face", trained_by="Hugging Face (SmolLM team)",
        license="Apache-2.0", license_url="https://www.apache.org/licenses/LICENSE-2.0",
        architecture="llama", profile="smollm2", thinking="none", kind="chat",
        default_system=_SMOLLM2_SYSTEM,
        summary="Hugging Face's SmolLM2 chat model.",
        parameters=1711376384, context=8192, kv_bytes_per_token=196608,
        weights_bytes={"bf16": 3422752768, "int8": 1813417984, "int4": 1107496960},
        sampling={'temperature': 0.2, 'top_p': 0.9},
        files=(
            _f("config.json", 908, "994f50b16abb4ae00880baefe03c10260b5bd608d2bf586f7056ca05a534feea"),
            _f("tokenizer.json", 2104556, "9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c"),
            _f("model.safetensors", 3422777952, "f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8"),
        ),
    ),
)


def _index() -> dict[str, CatalogModel]:
    table: dict[str, CatalogModel] = {}
    for model in CATALOG:
        for key in (model.name, *model.aliases):
            table[key.lower()] = model
    return table


_INDEX = _index()


def names_and_aliases() -> list[str]:
    return sorted(_INDEX)


def find(name: str) -> CatalogModel | None:
    """The catalog model with this name or alias (case does not matter), or None."""
    return _INDEX.get(name.strip().lower())


def resolve(name: str) -> CatalogModel:
    model = find(name)
    if model is None:
        close = difflib.get_close_matches(name.strip().lower(), names_and_aliases(), n=3, cutoff=0.5)
        hint = f" Did you mean {', '.join(close)}?" if close else " Run `asble models` to see them all."
        raise CatalogError(f"no model called {name!r} in the catalog.{hint}")
    return model


def by_source(repo: str | None, revision: str | None) -> CatalogModel | None:
    """The catalog entry that pins this exact repository revision (to recognise older installs)."""
    for model in CATALOG:
        if model.repo == repo and model.revision == revision:
            return model
    return None


def of_kind(kinds: Iterable[str]) -> list[CatalogModel]:
    wanted = set(kinds)
    return [m for m in CATALOG if m.kind in wanted]
