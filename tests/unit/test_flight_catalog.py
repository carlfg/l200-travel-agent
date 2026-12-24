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

"""Unit tests for airport/airline resolution and deterministic flight catalog."""

from __future__ import annotations

import datetime

from app.flight_catalog import (
    AIRPORTS,
    format_duration,
    generate_segment_flights,
    resolve_airline,
    resolve_airport,
    resolve_cabin_class,
)


def test_resolve_airport_by_code_and_city_alias() -> None:
    sfo = resolve_airport("sfo")
    assert sfo is not None
    assert sfo.code == "SFO"
    assert sfo.timezone == "America/Los_Angeles"

    nyc = resolve_airport("New York")
    assert nyc is not None
    assert nyc.code == "JFK"

    lga = resolve_airport("LaGuardia")
    assert lga is not None
    assert lga.code == "LGA"

    chicago = resolve_airport("Chicago")
    assert chicago is not None
    assert chicago.code == "ORD"

    tokyo = resolve_airport("Tokyo")
    assert tokyo is not None
    assert tokyo.code == "NRT"

    # Arbitrary 3-letter IATA fallback
    custom = resolve_airport("BOI")
    assert custom is not None
    assert custom.code == "BOI"

    assert resolve_airport("NotARealPlace123") is None


def test_resolve_airline_and_cabin_aliases() -> None:
    delta = resolve_airline("Delta")
    assert delta is not None and delta.code == "DL"

    united = resolve_airline("ua")
    assert united is not None and united.code == "UA"

    assert resolve_airline("no preference") is None
    assert resolve_airline("NonExistentAir") is None

    assert resolve_cabin_class("Premium Economy") == "premium_economy"
    assert resolve_cabin_class("business class") == "business"
    assert resolve_cabin_class("coach") == "economy"
    assert resolve_cabin_class("first") == "first"


def test_generate_segment_flights_deterministic_and_timezone_accurate() -> None:
    sfo = AIRPORTS["SFO"]
    jfk = AIRPORTS["JFK"]

    opts_a, err_a = generate_segment_flights(
        segment_index=0,
        origin=sfo,
        destination=jfk,
        departure_date="2027-05-10",
        cabin_class="business",
        preferred_airline_code="DL",
    )
    opts_b, err_b = generate_segment_flights(
        segment_index=0,
        origin=sfo,
        destination=jfk,
        departure_date="2027-05-10",
        cabin_class="business",
        preferred_airline_code="DL",
    )
    assert err_a is None and err_b is None
    assert len(opts_a) == 4
    assert opts_a == opts_b
    for opt in opts_a:
        assert opt.airline_code == "DL"
        assert opt.cabin_class == "business"
        dep_utc = datetime.datetime.fromisoformat(opt.departure_utc)
        arr_utc = datetime.datetime.fromisoformat(opt.arrival_utc)
        assert int((arr_utc - dep_utc).total_seconds() // 60) == opt.duration_minutes
        # SFO -> JFK should be roughly 5-6 hours.
        assert 280 <= opt.duration_minutes <= 400


def test_generate_segment_flights_reports_unsupported_cabin_and_intl() -> None:
    opts_cabin, err_cabin = generate_segment_flights(
        segment_index=0,
        origin=AIRPORTS["SFO"],
        destination=AIRPORTS["LAX"],
        departure_date="2027-05-10",
        cabin_class="first",
        preferred_airline_code="WN",
    )
    assert opts_cabin == []
    assert err_cabin is not None
    assert "does not offer first" in err_cabin

    opts_intl, err_intl = generate_segment_flights(
        segment_index=0,
        origin=AIRPORTS["SFO"],
        destination=AIRPORTS["LHR"],
        departure_date="2027-05-10",
        cabin_class="economy",
        preferred_airline_code="WN",
    )
    assert opts_intl == []
    assert err_intl is not None
    assert "does not operate international route" in err_intl


def test_format_duration() -> None:
    assert format_duration(135) == "2h 15m"
    assert format_duration(60) == "1h 00m"
    assert format_duration(45) == "0h 45m"
