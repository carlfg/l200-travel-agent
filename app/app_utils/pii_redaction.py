# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic PII detection and redaction utilities for logs and user prompts.

Designed for travel/flight workloads: masks sensitive personal and payment data
(credit cards, SSNs, emails, phone numbers, passports, Known Traveler Numbers,
labeled DOBs, loyalty numbers, and secrets) while preserving non-PII flight
fields such as IATA codes, ISO flight dates (YYYY-MM-DD), flight numbers,
durations, and prices.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

_SENSITIVE_KEY_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "authorization",
        "card_number",
        "credit_card",
        "cvv",
        "date_of_birth",
        "dob",
        "email",
        "email_address",
        "frequent_flyer_number",
        "ktn",
        "known_traveler_number",
        "passport",
        "passport_number",
        "password",
        "phone",
        "phone_number",
        "secret",
        "ssn",
        "token",
    }
)

# Order matters: secrets & structured identifiers run before broad digit patterns.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/-]{16,}=*", re.IGNORECASE),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b(?:sk|pk|rk)-(?:live|test|proj)?-?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(
        r"(?i)(\b(?:api[_-]?key|access[_-]?token|auth[_-]?token|client[_-]?secret|password)\s*[:=]\s*)(\S+)"
    ),
)

_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

_CREDIT_CARD_CANDIDATE_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"
)

_SSN_DASHED_PATTERN = re.compile(
    r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"
)
_SSN_LABELED_PATTERN = re.compile(
    r"(?i)(\b(?:ssn|social\s+security(?:\s+(?:number|no\.?|#))?)\s*[:=#-]?\s*)"
    r"(\d{3}[\s-]?\d{2}[\s-]?\d{4})\b"
)

_PASSPORT_LABELED_PATTERN = re.compile(
    r"(?i)(\bpassport(?:\s*(?:number|no\.?|#))?\s*[:=#-]?\s*)([A-Z0-9]{6,12})\b"
)

_KTN_LABELED_PATTERN = re.compile(
    r"(?i)(\b(?:ktn|known\s+traveler(?:\s*(?:number|no\.?|#))?|passid|"
    r"tsa\s+precheck(?:\s*(?:number|no\.?|#))?)\s*[:=#-]?\s*)([A-Z0-9-]{7,14})\b"
)

_DOB_LABELED_PATTERN = re.compile(
    r"(?i)(\b(?:dob|date\s+of\s+birth|birth\s*date|birthday|born(?:\s+on)?)\s*[:=#-]?\s*)"
    r"(\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})\b"
)

_LOYALTY_LABELED_PATTERN = re.compile(
    r"(?i)(\b(?:frequent\s+flyer|mileageplus|skymiles|aadvantage|loyalty)"
    r"(?:\s*(?:number|no\.?|#|id))?\s*[:=#-]?\s*)([A-Z0-9-]{6,15})\b"
)

_PHONE_FORMATTED_PATTERN = re.compile(
    r"(?<!\d)(?:\+\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\b\d{3}[\s.-])\s?\d{3}[\s.-]\d{4}(?!\d)"
)

_PHONE_LABELED_PATTERN = re.compile(
    r"(?i)(\b(?:phone|tel|telephone|mobile|cell)(?:\s*(?:number|no\.?|#))?\s*[:=#-]?\s*)"
    r"(\+?\d[\d\s().-]{8,16}\d)"
)


@dataclass
class RedactionResult:
    """Result of applying PII redaction to a string."""

    text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def redacted_total(self) -> int:
        return sum(self.counts.values())


def _is_valid_luhn(digits: str) -> bool:
    """Return True if a numeric string satisfies the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _merge_counts(target: dict[str, int], additions: dict[str, int]) -> None:
    for key, count in additions.items():
        if count > 0:
            target[key] = target.get(key, 0) + count


def redact_pii(text: str) -> RedactionResult:
    """Detect and mask sensitive PII/secrets in text, returning redacted text and counts."""
    if not text:
        return RedactionResult(text=text, counts={})

    redacted = text
    counts: dict[str, int] = {}

    def _bump(category: str, n: int = 1) -> None:
        if n > 0:
            counts[category] = counts.get(category, 0) + n

    # 1. Secrets / API keys / Bearer tokens
    for pattern in _SECRET_PATTERNS:
        if pattern.groups == 2:
            redacted, n = pattern.subn(r"\1[REDACTED_SECRET]", redacted)
        else:
            redacted, n = pattern.subn("[REDACTED_SECRET]", redacted)
        _bump("secret", n)

    # 2. Email addresses
    redacted, n = _EMAIL_PATTERN.subn("[REDACTED_EMAIL]", redacted)
    _bump("email", n)

    # 3. Payment card numbers (Luhn-validated)
    def _replace_card(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"\D", "", raw)
        if _is_valid_luhn(digits):
            _bump("credit_card", 1)
            # Preserve trailing space if the regex matched one at the end.
            trailing = raw[len(raw.rstrip(" -")) :]
            return f"[REDACTED_CREDIT_CARD]{trailing}"
        return raw

    redacted = _CREDIT_CARD_CANDIDATE_PATTERN.sub(_replace_card, redacted)

    # 4. Social Security Numbers
    redacted, n = _SSN_LABELED_PATTERN.subn(r"\1[REDACTED_SSN]", redacted)
    _bump("ssn", n)
    redacted, n = _SSN_DASHED_PATTERN.subn("[REDACTED_SSN]", redacted)
    _bump("ssn", n)

    # 5. Context-aware travel PII (preserve labels, mask values)
    redacted, n = _PASSPORT_LABELED_PATTERN.subn(r"\1[REDACTED_PASSPORT]", redacted)
    _bump("passport", n)

    redacted, n = _KTN_LABELED_PATTERN.subn(r"\1[REDACTED_KTN]", redacted)
    _bump("ktn", n)

    redacted, n = _DOB_LABELED_PATTERN.subn(r"\1[REDACTED_DOB]", redacted)
    _bump("dob", n)

    redacted, n = _LOYALTY_LABELED_PATTERN.subn(r"\1[REDACTED_LOYALTY_ID]", redacted)
    _bump("loyalty_id", n)

    # 6. Phone numbers
    redacted, n = _PHONE_LABELED_PATTERN.subn(r"\1[REDACTED_PHONE]", redacted)
    _bump("phone", n)
    redacted, n = _PHONE_FORMATTED_PATTERN.subn("[REDACTED_PHONE]", redacted)
    _bump("phone", n)

    return RedactionResult(text=redacted, counts=counts)


def redact_structure(value: Any) -> tuple[Any, dict[str, int]]:
    """Recursively redact PII across nested dicts, lists, tuples, strings, and BaseModels."""
    counts: dict[str, int] = {}

    if isinstance(value, str):
        res = redact_pii(value)
        return res.text, res.counts

    if isinstance(value, BaseModel):
        return redact_structure(value.model_dump())

    if isinstance(value, dict):
        cleaned_dict: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str.lower() in _SENSITIVE_KEY_NAMES and v not in (None, ""):
                cleaned_dict[key_str] = f"[REDACTED_{key_str.upper()}]"
                _merge_counts(counts, {key_str.lower(): 1})
            else:
                cleaned_val, sub_counts = redact_structure(v)
                cleaned_dict[key_str] = cleaned_val
                _merge_counts(counts, sub_counts)
        return cleaned_dict, counts

    if isinstance(value, list):
        cleaned_list: list[Any] = []
        for item in value:
            cleaned_item, sub_counts = redact_structure(item)
            cleaned_list.append(cleaned_item)
            _merge_counts(counts, sub_counts)
        return cleaned_list, counts

    if isinstance(value, tuple):
        cleaned_items: list[Any] = []
        for item in value:
            cleaned_item, sub_counts = redact_structure(item)
            cleaned_items.append(cleaned_item)
            _merge_counts(counts, sub_counts)
        return tuple(cleaned_items), counts

    return value, counts
