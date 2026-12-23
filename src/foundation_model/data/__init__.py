"""Data pipeline: manifests, readers, filtering, deduplication, splits, contamination, packing.

Nothing here downloads or processes data on import.  Preparation and downloads require
explicit owner action (see :mod:`foundation_model.data.pipeline` and
:mod:`foundation_model.data.download`).
"""

from foundation_model.data.contamination import ContaminationIndex, ContaminationResult
from foundation_model.data.deduplication import DedupReport, MinHasher, NearDuplicateIndex, deduplicate, exact_hash
from foundation_model.data.filtering import FilterDecision, QualityFilter, QualityFilterConfig, text_statistics
from foundation_model.data.manifests import DataFile, DatasetManifest, LicenseInfo, ProvenanceInfo, create_manifest
from foundation_model.data.packing import TokenShard, pack_documents, write_token_shard
from foundation_model.data.readers import Record, iter_manifest, read_file
from foundation_model.data.splits import assign_split
from foundation_model.data.validation import validate_conversation_record, validate_preference_record

__all__ = [
    "ContaminationIndex",
    "ContaminationResult",
    "DataFile",
    "DatasetManifest",
    "DedupReport",
    "FilterDecision",
    "LicenseInfo",
    "MinHasher",
    "NearDuplicateIndex",
    "ProvenanceInfo",
    "QualityFilter",
    "QualityFilterConfig",
    "Record",
    "TokenShard",
    "assign_split",
    "create_manifest",
    "deduplicate",
    "exact_hash",
    "iter_manifest",
    "pack_documents",
    "read_file",
    "text_statistics",
    "validate_conversation_record",
    "validate_preference_record",
    "write_token_shard",
]
