"""Dataset manifests: what a dataset is, where its files are, and whether it may be used.

A manifest is a YAML file::

    format_version: 1
    name: my-corpus
    version: "2027-01-15"
    description: Internal support conversations, de-identified.
    text_field: text
    license:
      spdx: CC-BY-4.0            # or "proprietary", "unknown", ...
      reviewed: false            # the owner sets true after checking the terms
      reviewed_by: ""
      notes: ""
    provenance:
      source: user-supplied       # where the data came from
      collected_at: "2027-01-10"
      authorized_for_training: false   # explicit owner authorization
      contains_personal_data: unknown  # yes | no | unknown
      personal_data_reviewed_by: ""    # who reviewed it; needed for training when the above is yes
    files:
      - path: corpus/part-0000.jsonl   # relative to the manifest's directory
        format: jsonl                  # text | jsonl | csv | parquet | conversations | preferences | tokens
        sha256: "..."                  # recommended
        num_records: 1000
        languages: [en, hi, mr]
        domain: conversation

Nothing in this project assumes that data is legally usable for training: a manifest is
training-ready only when the owner has marked the license as reviewed **and** the data as
authorized for training.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from foundation_model.core.config import from_dict, sha256_file, to_plain
from foundation_model.core.errors import DatasetError, UnsafeOperationError

FILE_FORMATS = ("text", "jsonl", "csv", "parquet", "conversations", "preferences", "tokens")
MANIFEST_FORMAT_VERSION = 1
_REMOTE = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)


PERSONAL_DATA_VALUES = ("yes", "no", "unknown")


@dataclass
class LicenseInfo:
    spdx: str = "unknown"
    reviewed: bool = False
    reviewed_by: str = ""
    notes: str = ""


@dataclass
class ProvenanceInfo:
    source: str = ""
    collected_at: str = ""
    authorized_for_training: bool = False
    contains_personal_data: str = "unknown"  # yes | no | unknown
    personal_data_reviewed_by: str = ""  # the owner who reviewed the personal data (needed when "yes")


@dataclass
class DataFile:
    path: str
    format: str = "jsonl"
    sha256: str | None = None
    num_records: int | None = None
    languages: list[str] = field(default_factory=list)
    domain: str = ""


@dataclass
class DatasetManifest:
    name: str
    version: str = ""
    description: str = ""
    format_version: int = MANIFEST_FORMAT_VERSION
    text_field: str = "text"
    license: LicenseInfo = field(default_factory=LicenseInfo)
    provenance: ProvenanceInfo = field(default_factory=ProvenanceInfo)
    files: list[DataFile] = field(default_factory=list)
    root: str | None = None  # directory the file paths are relative to (set on load)

    # ------------------------------------------------------------------ io
    @classmethod
    def load(cls, path: str | Path) -> DatasetManifest:
        if _REMOTE.match(str(path)):
            raise UnsafeOperationError("manifests must be local files")
        file = Path(path)
        if not file.is_file():
            raise DatasetError(f"manifest {file} does not exist")
        data = yaml.safe_load(file.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            raise DatasetError("manifest must be a YAML mapping")
        manifest = from_dict(cls, data)
        manifest.root = str(file.resolve().parent)
        return manifest

    def save(self, path: str | Path) -> None:
        data = to_plain(self)
        data.pop("root", None)
        Path(path).write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")

    def resolve(self, data_file: DataFile) -> Path:
        if _REMOTE.match(data_file.path):
            raise UnsafeOperationError(f"manifest file entries must be local paths, got {data_file.path!r}")
        path = Path(data_file.path).expanduser()
        if not path.is_absolute() and self.root:
            path = Path(self.root) / path
        return path

    # ------------------------------------------------------------------ checks
    def problems(self, *, check_files: bool = True, verify_hashes: bool = False) -> list[str]:
        issues = []
        if self.format_version != MANIFEST_FORMAT_VERSION:
            issues.append(f"unsupported manifest format_version {self.format_version}")
        if not self.name.strip():
            issues.append("name is empty")
        if not self.files:
            issues.append("manifest lists no files")
        if self.provenance.contains_personal_data not in PERSONAL_DATA_VALUES:
            issues.append(f"provenance.contains_personal_data must be yes, no or unknown, not "
                          f"{self.provenance.contains_personal_data!r}")
        for entry in self.files:
            if entry.format not in FILE_FORMATS:
                issues.append(f"{entry.path}: unknown format {entry.format!r}")
            try:
                path = self.resolve(entry)
            except UnsafeOperationError as exc:
                issues.append(str(exc))
                continue
            if check_files and not path.is_file():
                issues.append(f"{entry.path}: file not found ({path})")
            elif check_files and verify_hashes:
                if not entry.sha256:
                    issues.append(f"{entry.path}: no sha256 recorded")
                elif sha256_file(path) != entry.sha256:
                    issues.append(f"{entry.path}: sha256 mismatch (file changed since the manifest was written)")
        return issues

    def training_problems(self) -> list[str]:
        """Reasons the data may NOT be used for training (empty list = authorized)."""
        issues = []
        if not self.license.reviewed:
            issues.append("license.reviewed is false: the owner has not reviewed the license terms")
        if not self.license.reviewed_by.strip():
            issues.append("license.reviewed_by is empty")
        if self.license.spdx.strip().lower() in ("", "unknown"):
            issues.append("license.spdx is unknown")
        if not self.provenance.authorized_for_training:
            issues.append("provenance.authorized_for_training is false")
        if not self.provenance.source.strip():
            issues.append("provenance.source is empty")
        if self.provenance.contains_personal_data == "yes" and not self.provenance.personal_data_reviewed_by.strip():
            issues.append("provenance.contains_personal_data is yes and personal_data_reviewed_by is empty: the owner "
                          "has not reviewed the personal data")
        return issues

    def version_record(self, path: str | Path) -> dict[str, Any]:
        """What identifies this dataset's content: its name and version, the manifest's own sha256 and,
        for each file, the sha256 the manifest records and the file's size.

        The file hashes are the manifest's: check them against the files first
        (``problems(verify_hashes=True)``), as training does."""
        files = []
        for entry in self.files:
            file = self.resolve(entry)
            files.append({"path": entry.path, "sha256": entry.sha256, "bytes": file.stat().st_size if file.is_file() else None,
                          "num_records": entry.num_records})
        return {"manifest": str(path), "manifest_sha256": sha256_file(path), "name": self.name, "version": self.version,
                "files": files}

    def personal_data_reviewed(self) -> bool:
        """True when the owner has said the data holds personal data and named who reviewed it."""
        return self.provenance.contains_personal_data == "yes" and bool(self.provenance.personal_data_reviewed_by.strip())

    def to_dict(self) -> dict[str, Any]:
        return to_plain(self)


def create_manifest(
    name: str,
    files: list[str | Path],
    *,
    file_format: str = "jsonl",
    root: str | Path | None = None,
    compute_hashes: bool = True,
) -> DatasetManifest:
    """Skeleton manifest for user-supplied local files.

    License and authorization fields start in the *not reviewed / not authorized* state;
    only the owner can change them.
    """
    base = Path(root).resolve() if root else None
    entries = []
    for f in files:
        if _REMOTE.match(str(f)):
            raise UnsafeOperationError("only local files can be added to a manifest")
        path = Path(f).resolve()
        if not path.is_file():
            raise DatasetError(f"{path} does not exist")
        rel = str(path.relative_to(base)) if base and path.is_relative_to(base) else str(path)
        entries.append(DataFile(path=rel, format=file_format, sha256=sha256_file(path) if compute_hashes else None))
    return DatasetManifest(
        name=name,
        files=entries,
        provenance=ProvenanceInfo(source="user-supplied"),
        root=str(base) if base else None,  # relative paths resolve against root (also after save + load)
    )
