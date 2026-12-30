"""Spot text that looks like personal data before it is used for training.

A heuristic, not a judgement: it finds strings shaped like an email address, a phone number, a
public IP address, a payment card number or an IBAN, and reports how many records have them and
which records they are, never the strings themselves (a report must not copy the personal data
it found).  The owner reviews the records and decides; see ``DatasetManifest.training_problems``
and ``fm data personal-data``.

To keep false alarms rare, each pattern needs the form people write: phone numbers need a leading
``+`` or separators, card numbers groups of four digits that pass the Luhn check, IBANs the ISO
13616 check digits, and IP addresses must be public.  Addresses in the domains reserved for
examples (RFC 2606: example.com, .test, .invalid, ...) and numbers with the fictional 555
exchange are left out.  A record with none of these can still hold personal data, such as a
name and a street; the scan does not claim otherwise.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from foundation_model.data.manifests import DatasetManifest

__all__ = ["KINDS", "PersonalDataScan", "find_personal_data", "personal_data_problem", "record_texts",
           "review_message", "scan_manifest", "scan_records", "texts_of"]

KINDS = ("email", "phone", "ip_address", "card_number", "iban")

_EMAIL = re.compile(r"(?<![\w.%+-])[A-Za-z0-9._%+-]+@((?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?\.)+[A-Za-z]{2,})"
                    r"(?![\w-])")
_EXAMPLE_DOMAINS = ("example.com", "example.org", "example.net")
_EXAMPLE_SUFFIXES = (".example", ".test", ".invalid", ".localhost")
_PHONE_PLUS = re.compile(r"(?<![\w+])\+\d{1,3}(?:[ .-]?\(?\d{1,4}\)?){2,5}(?!\w)")
_PHONE_GROUPED = re.compile(r"(?<![\w.-])\(?(\d{3})\)?[ .-](\d{3})[ .-](\d{4})(?![\w.-])")
_IPV4 = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.])")
_CARD = re.compile(r"(?<![\w-])\d{4}(?:[ -]\d{4}){2}[ -]\d{1,7}(?![\w-])")
_IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?(?![A-Za-z0-9])")


def _example_domain(domain: str) -> bool:
    domain = domain.lower()
    return domain in _EXAMPLE_DOMAINS or domain.endswith(tuple("." + d for d in _EXAMPLE_DOMAINS)) or \
        domain.endswith(_EXAMPLE_SUFFIXES)


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def _iban_valid(text: str) -> bool:
    compact = text.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    moved = compact[4:] + compact[:4]
    return int("".join(str(int(ch, 36)) for ch in moved)) % 97 == 1


def find_personal_data(text: str) -> Counter[str]:
    """How many strings of each kind in ``text`` look like personal data."""
    found: Counter[str] = Counter()
    for match in _EMAIL.finditer(text):
        if not _example_domain(match.group(1)):
            found["email"] += 1
    phones, spans = 0, []
    for match in _PHONE_PLUS.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if not 8 <= len(digits) <= 15:
            continue
        spans.append(match.span())
        if not (len(digits) == 11 and digits.startswith("1") and digits[4:7] == "555"):  # +1 NXX 555: fictional
            phones += 1
    for match in _PHONE_GROUPED.finditer(text):
        if match.group(2) != "555" and not any(start <= match.start() < end for start, end in spans):
            phones += 1
    if phones:
        found["phone"] = phones
    for match in _IPV4.finditer(text):
        try:
            address = ipaddress.ip_address(match.group(0))
        except ValueError:
            continue
        if address.is_global:
            found["ip_address"] += 1
    for match in _CARD.finditer(text):
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19 and len(set(digits)) > 1 and _luhn(digits):
            found["card_number"] += 1
    for match in _IBAN.finditer(text):
        if _iban_valid(match.group(0)):
            found["iban"] += 1
    return found


def record_texts(record: Mapping[str, Any]) -> list[str]:
    """The texts a dataset record trains on: ``text``, the contents of ``messages``, and a preference
    pair's ``prompt``, ``chosen`` and ``rejected`` (each a string or a list of messages)."""
    texts = []
    for key in ("text", "messages", "prompt", "chosen", "rejected"):
        value = record.get(key)
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, list):
            texts.extend(m["content"] for m in value if isinstance(m, Mapping) and isinstance(m.get("content"), str))
    return texts


def texts_of(record: Any) -> list[str]:
    """The texts of a ``data.readers.Record``: its ``text`` and those of its fields (conversation and
    preference records keep their messages in the fields, with an empty ``text``)."""
    texts = record_texts(record.data) if record.data else []
    if record.text and record.text not in texts:
        texts.insert(0, record.text)
    return texts


@dataclass
class PersonalDataScan:
    records: int = 0
    flagged: int = 0
    kinds: Counter[str] = field(default_factory=Counter)
    examples: list[str] = field(default_factory=list)  # ids of flagged records, never what was found

    def to_dict(self) -> dict[str, Any]:
        return {"records": self.records, "flagged_records": self.flagged, "kinds": dict(self.kinds),
                "flagged_record_ids": list(self.examples)}


def review_message(scan: PersonalDataScan, contains_personal_data: str, manifest_path: str = "MANIFEST") -> str:
    kinds = ", ".join(f"{kind} {count}" for kind, count in sorted(scan.kinds.items()))
    shown = ", ".join(scan.examples[:5]) + (", ..." if scan.flagged > 5 else "")
    return (f"{scan.flagged} of {scan.records} records look like they contain personal data ({kinds}), e.g. "
            f"{shown}; the manifest says contains_personal_data: {contains_personal_data}. Review them "
            f"(fm data personal-data {manifest_path} lists them): remove them, or, if they may be used, set "
            "provenance.contains_personal_data: yes and personal_data_reviewed_by: <your name>")


def scan_manifest(manifest: DatasetManifest, *, max_records: int | None = None, examples: int = 20) -> PersonalDataScan:
    """Scan every record of a manifest's text files (packed token shards were scanned when they were made)."""
    from foundation_model.data.readers import iter_manifest

    readable = dataclasses.replace(manifest, files=[f for f in manifest.files if f.format != "tokens"])
    if not readable.files:
        return PersonalDataScan()
    return scan_records(((r.record_id, texts_of(r)) for r in iter_manifest(readable, max_records=max_records)),
                        examples=examples)


def personal_data_problem(manifest: DatasetManifest, *, manifest_path: str = "MANIFEST",
                          max_records: int | None = None) -> str | None:
    """Why the data may not be used yet, or None: records that look like they hold personal data the
    owner has not reviewed (the manifest does not say ``contains_personal_data: yes`` with a reviewer)."""
    if manifest.personal_data_reviewed():
        return None
    scan = scan_manifest(manifest, max_records=max_records)
    return review_message(scan, manifest.provenance.contains_personal_data, manifest_path) if scan.flagged else None


def scan_records(records: Iterable[tuple[str, Iterable[str]]], *, examples: int = 20) -> PersonalDataScan:
    """Scan ``(record id, texts)`` pairs; up to ``examples`` flagged ids are kept for the owner's review."""
    scan = PersonalDataScan()
    for record_id, texts in records:
        scan.records += 1
        found: Counter[str] = Counter()
        for text in texts:
            found.update(find_personal_data(text))
        if found:
            scan.flagged += 1
            scan.kinds.update(found)
            if len(scan.examples) < examples:
                scan.examples.append(record_id)
    return scan
