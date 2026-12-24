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

"""Unit tests for PII detection and redaction utilities."""

from __future__ import annotations

from app.app_utils.pii_redaction import redact_pii, redact_structure
from app.models import RequestedSegment


def test_redacts_email_phone_ssn_and_luhn_credit_card() -> None:
    text = (
        "Book SFO to JFK on 2027-05-15. Contact jane.doe@example.com or "
        "(415) 555-0199. Pay with 4111-1111-1111-1111, SSN 123-45-6789."
    )
    res = redact_pii(text)

    assert "jane.doe@example.com" not in res.text
    assert "(415) 555-0199" not in res.text
    assert "4111-1111-1111-1111" not in res.text
    assert "123-45-6789" not in res.text
    assert "[REDACTED_EMAIL]" in res.text
    assert "[REDACTED_PHONE]" in res.text
    assert "[REDACTED_CREDIT_CARD]" in res.text
    assert "[REDACTED_SSN]" in res.text
    assert res.counts == {"email": 1, "phone": 1, "credit_card": 1, "ssn": 1}
    # Flight data preserved untouched.
    assert "SFO" in res.text
    assert "JFK" in res.text
    assert "2027-05-15" in res.text


def test_redacts_travel_specific_pii_and_secrets_while_preserving_flight_dates() -> None:
    text = (
        "Fly LAX to LHR on 2027-08-20, passport #A12345678, KTN: TT9876543, "
        "DOB: 1988-04-12, SkyMiles #SM1234567, Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    )
    res = redact_pii(text)

    assert "A12345678" not in res.text
    assert "TT9876543" not in res.text
    assert "1988-04-12" not in res.text
    assert "SM1234567" not in res.text
    assert "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9" not in res.text

    assert "passport #[REDACTED_PASSPORT]" in res.text
    assert "KTN: [REDACTED_KTN]" in res.text
    assert "DOB: [REDACTED_DOB]" in res.text
    assert "SkyMiles #[REDACTED_LOYALTY_ID]" in res.text
    assert "[REDACTED_SECRET]" in res.text
    # Flight departure date (unlabeled as DOB) must stay intact.
    assert "2027-08-20" in res.text
    assert "LAX" in res.text
    assert "LHR" in res.text


def test_non_luhn_digit_sequence_and_normal_flight_prompt_are_not_corrupted() -> None:
    text = (
        "Check a multi-leg flight: SFO -> DEN (UA 7693) on 2027-05-15 in economy "
        "and DEN -> JFK (DL 1420) on 2027-05-15 in business for $1,965.48 "
        "(order ref 1234567890123456)."
    )
    res = redact_pii(text)
    assert res.redacted_total == 0
    assert res.text == text


def test_redact_structure_masks_nested_values_and_sensitive_keys() -> None:
    payload = {
        "email": "traveler@example.com",
        "nested": {
            "notes": ["Call me at +1 212-555-0147", "Fly SFO to ORD on 2027-06-01"],
            "passport_number": "X9988776",
        },
        "segment": RequestedSegment(
            origin="SFO",
            destination="ORD",
            departure_date="2027-06-01",
            preferred_airline="United",
        ),
    }
    cleaned, counts = redact_structure(payload)
    assert cleaned["email"] == "[REDACTED_EMAIL]"
    assert cleaned["nested"]["passport_number"] == "[REDACTED_PASSPORT_NUMBER]"
    assert cleaned["nested"]["notes"][0] == "Call me at [REDACTED_PHONE]"
    assert cleaned["nested"]["notes"][1] == "Fly SFO to ORD on 2027-06-01"
    assert cleaned["segment"]["origin"] == "SFO"
    assert counts["email"] == 1
    assert counts["passport_number"] == 1
    assert counts["phone"] == 1
