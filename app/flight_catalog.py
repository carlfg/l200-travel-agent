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

"""Deterministic airport metadata, airline catalog, and flight schedule generator."""

from __future__ import annotations

import datetime
import hashlib
import math
from dataclasses import dataclass
from zoneinfo import ZoneInfo

from app.models import CabinClass, FlightOption


@dataclass(frozen=True)
class AirportInfo:
    """Metadata for an airport used to compute accurate durations and timezones."""

    code: str
    name: str
    city: str
    country: str
    timezone: str
    lat: float
    lon: float
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class AirlineInfo:
    """Airline profile including pricing multiplier, cabins, and round-trip discount."""

    code: str
    name: str
    price_multiplier: float
    round_trip_discount: float
    supported_cabins: tuple[CabinClass, ...]
    international: bool = True
    aliases: tuple[str, ...] = ()


AIRPORTS: dict[str, AirportInfo] = {
    # United States hubs
    "SFO": AirportInfo(
        "SFO",
        "San Francisco International Airport",
        "San Francisco",
        "US",
        "America/Los_Angeles",
        37.6213,
        -122.3790,
        ("san francisco", "sf", "bay area"),
    ),
    "LAX": AirportInfo(
        "LAX",
        "Los Angeles International Airport",
        "Los Angeles",
        "US",
        "America/Los_Angeles",
        33.9416,
        -118.4085,
        ("los angeles", "la"),
    ),
    "SEA": AirportInfo(
        "SEA",
        "Seattle-Tacoma International Airport",
        "Seattle",
        "US",
        "America/Los_Angeles",
        47.4502,
        -122.3088,
        ("seattle", "seatac"),
    ),
    "SAN": AirportInfo(
        "SAN",
        "San Diego International Airport",
        "San Diego",
        "US",
        "America/Los_Angeles",
        32.7338,
        -117.1933,
        ("san diego",),
    ),
    "PDX": AirportInfo(
        "PDX",
        "Portland International Airport",
        "Portland",
        "US",
        "America/Los_Angeles",
        45.5898,
        -122.5951,
        ("portland",),
    ),
    "LAS": AirportInfo(
        "LAS",
        "Harry Reid International Airport",
        "Las Vegas",
        "US",
        "America/Los_Angeles",
        36.0840,
        -115.1537,
        ("las vegas", "vegas"),
    ),
    "PHX": AirportInfo(
        "PHX",
        "Phoenix Sky Harbor International Airport",
        "Phoenix",
        "US",
        "America/Phoenix",
        33.4342,
        -112.0116,
        ("phoenix",),
    ),
    "DEN": AirportInfo(
        "DEN",
        "Denver International Airport",
        "Denver",
        "US",
        "America/Denver",
        39.8561,
        -104.6737,
        ("denver",),
    ),
    "SLC": AirportInfo(
        "SLC",
        "Salt Lake City International Airport",
        "Salt Lake City",
        "US",
        "America/Denver",
        40.7899,
        -111.9791,
        ("salt lake city", "salt lake"),
    ),
    "ORD": AirportInfo(
        "ORD",
        "Chicago O'Hare International Airport",
        "Chicago",
        "US",
        "America/Chicago",
        41.9742,
        -87.9073,
        ("chicago", "o'hare", "ohare"),
    ),
    "MDW": AirportInfo(
        "MDW",
        "Chicago Midway International Airport",
        "Chicago",
        "US",
        "America/Chicago",
        41.7868,
        -87.7522,
        ("midway",),
    ),
    "DFW": AirportInfo(
        "DFW",
        "Dallas/Fort Worth International Airport",
        "Dallas",
        "US",
        "America/Chicago",
        32.8998,
        -97.0403,
        ("dallas", "fort worth", "dallas fort worth"),
    ),
    "IAH": AirportInfo(
        "IAH",
        "George Bush Intercontinental Airport",
        "Houston",
        "US",
        "America/Chicago",
        29.9902,
        -95.3368,
        ("houston",),
    ),
    "AUS": AirportInfo(
        "AUS",
        "Austin-Bergstrom International Airport",
        "Austin",
        "US",
        "America/Chicago",
        30.1975,
        -97.6664,
        ("austin",),
    ),
    "MSP": AirportInfo(
        "MSP",
        "Minneapolis-Saint Paul International Airport",
        "Minneapolis",
        "US",
        "America/Chicago",
        44.8848,
        -93.2223,
        ("minneapolis", "st paul", "saint paul"),
    ),
    "ATL": AirportInfo(
        "ATL",
        "Hartsfield-Jackson Atlanta International Airport",
        "Atlanta",
        "US",
        "America/New_York",
        33.6407,
        -84.4277,
        ("atlanta",),
    ),
    "MIA": AirportInfo(
        "MIA",
        "Miami International Airport",
        "Miami",
        "US",
        "America/New_York",
        25.7959,
        -80.2870,
        ("miami",),
    ),
    "MCO": AirportInfo(
        "MCO",
        "Orlando International Airport",
        "Orlando",
        "US",
        "America/New_York",
        28.4312,
        -81.3081,
        ("orlando",),
    ),
    "CLT": AirportInfo(
        "CLT",
        "Charlotte Douglas International Airport",
        "Charlotte",
        "US",
        "America/New_York",
        35.2144,
        -80.9473,
        ("charlotte",),
    ),
    "DTW": AirportInfo(
        "DTW",
        "Detroit Metropolitan Wayne County Airport",
        "Detroit",
        "US",
        "America/New_York",
        42.2162,
        -83.3554,
        ("detroit",),
    ),
    "IAD": AirportInfo(
        "IAD",
        "Washington Dulles International Airport",
        "Washington, D.C.",
        "US",
        "America/New_York",
        38.9531,
        -77.4565,
        ("washington", "washington dc", "washington d.c.", "dulles", "dc"),
    ),
    "DCA": AirportInfo(
        "DCA",
        "Ronald Reagan Washington National Airport",
        "Washington, D.C.",
        "US",
        "America/New_York",
        38.8512,
        -77.0402,
        ("reagan", "reagan national"),
    ),
    "PHL": AirportInfo(
        "PHL",
        "Philadelphia International Airport",
        "Philadelphia",
        "US",
        "America/New_York",
        39.8744,
        -75.2424,
        ("philadelphia", "philly"),
    ),
    "JFK": AirportInfo(
        "JFK",
        "John F. Kennedy International Airport",
        "New York",
        "US",
        "America/New_York",
        40.6413,
        -73.7781,
        ("new york", "nyc", "new york city", "kennedy"),
    ),
    "EWR": AirportInfo(
        "EWR",
        "Newark Liberty International Airport",
        "Newark",
        "US",
        "America/New_York",
        40.6895,
        -74.1745,
        ("newark",),
    ),
    "LGA": AirportInfo(
        "LGA",
        "LaGuardia Airport",
        "New York",
        "US",
        "America/New_York",
        40.7769,
        -73.8740,
        ("laguardia",),
    ),
    "BOS": AirportInfo(
        "BOS",
        "Boston Logan International Airport",
        "Boston",
        "US",
        "America/New_York",
        42.3656,
        -71.0096,
        ("boston", "logan"),
    ),
    "HNL": AirportInfo(
        "HNL",
        "Daniel K. Inouye International Airport",
        "Honolulu",
        "US",
        "Pacific/Honolulu",
        21.3187,
        -157.9225,
        ("honolulu", "hawaii", "oahu"),
    ),
    # International hubs
    "YYZ": AirportInfo(
        "YYZ",
        "Toronto Pearson International Airport",
        "Toronto",
        "CA",
        "America/Toronto",
        43.6777,
        -79.6248,
        ("toronto",),
    ),
    "YVR": AirportInfo(
        "YVR",
        "Vancouver International Airport",
        "Vancouver",
        "CA",
        "America/Vancouver",
        49.1967,
        -123.1815,
        ("vancouver",),
    ),
    "MEX": AirportInfo(
        "MEX",
        "Mexico City International Airport",
        "Mexico City",
        "MX",
        "America/Mexico_City",
        19.4361,
        -99.0719,
        ("mexico city",),
    ),
    "LHR": AirportInfo(
        "LHR",
        "London Heathrow Airport",
        "London",
        "GB",
        "Europe/London",
        51.4700,
        -0.4543,
        ("london", "heathrow"),
    ),
    "CDG": AirportInfo(
        "CDG",
        "Paris Charles de Gaulle Airport",
        "Paris",
        "FR",
        "Europe/Paris",
        49.0097,
        2.5479,
        ("paris", "charles de gaulle"),
    ),
    "FRA": AirportInfo(
        "FRA",
        "Frankfurt Airport",
        "Frankfurt",
        "DE",
        "Europe/Berlin",
        50.0379,
        8.5622,
        ("frankfurt",),
    ),
    "AMS": AirportInfo(
        "AMS",
        "Amsterdam Airport Schiphol",
        "Amsterdam",
        "NL",
        "Europe/Amsterdam",
        52.3105,
        4.7683,
        ("amsterdam", "schiphol"),
    ),
    "MAD": AirportInfo(
        "MAD",
        "Adolfo Suárez Madrid-Barajas Airport",
        "Madrid",
        "ES",
        "Europe/Madrid",
        40.4983,
        -3.5676,
        ("madrid",),
    ),
    "FCO": AirportInfo(
        "FCO",
        "Leonardo da Vinci-Fiumicino Airport",
        "Rome",
        "IT",
        "Europe/Rome",
        41.8003,
        12.2389,
        ("rome", "fiumicino"),
    ),
    "ZRH": AirportInfo(
        "ZRH",
        "Zurich Airport",
        "Zurich",
        "CH",
        "Europe/Zurich",
        47.4647,
        8.5492,
        ("zurich",),
    ),
    "DUB": AirportInfo(
        "DUB",
        "Dublin Airport",
        "Dublin",
        "IE",
        "Europe/Dublin",
        53.4264,
        -6.2499,
        ("dublin",),
    ),
    "DXB": AirportInfo(
        "DXB",
        "Dubai International Airport",
        "Dubai",
        "AE",
        "Asia/Dubai",
        25.2532,
        55.3657,
        ("dubai",),
    ),
    "NRT": AirportInfo(
        "NRT",
        "Narita International Airport",
        "Tokyo",
        "JP",
        "Asia/Tokyo",
        35.7720,
        140.3929,
        ("tokyo", "narita"),
    ),
    "HND": AirportInfo(
        "HND",
        "Tokyo Haneda Airport",
        "Tokyo",
        "JP",
        "Asia/Tokyo",
        35.5494,
        139.7798,
        ("haneda",),
    ),
    "ICN": AirportInfo(
        "ICN",
        "Incheon International Airport",
        "Seoul",
        "KR",
        "Asia/Seoul",
        37.4602,
        126.4407,
        ("seoul", "incheon"),
    ),
    "SIN": AirportInfo(
        "SIN",
        "Singapore Changi Airport",
        "Singapore",
        "SG",
        "Asia/Singapore",
        1.3644,
        103.9915,
        ("singapore", "changi"),
    ),
    "HKG": AirportInfo(
        "HKG",
        "Hong Kong International Airport",
        "Hong Kong",
        "HK",
        "Asia/Hong_Kong",
        22.3080,
        113.9185,
        ("hong kong",),
    ),
    "SYD": AirportInfo(
        "SYD",
        "Sydney Kingsford Smith Airport",
        "Sydney",
        "AU",
        "Australia/Sydney",
        -33.9399,
        151.1753,
        ("sydney",),
    ),
}

AIRLINES: dict[str, AirlineInfo] = {
    "DL": AirlineInfo(
        code="DL",
        name="Delta Air Lines",
        price_multiplier=1.06,
        round_trip_discount=0.18,
        supported_cabins=("economy", "premium_economy", "business", "first"),
        international=True,
        aliases=("delta", "delta air lines", "delta airlines"),
    ),
    "UA": AirlineInfo(
        code="UA",
        name="United Airlines",
        price_multiplier=1.03,
        round_trip_discount=0.17,
        supported_cabins=("economy", "premium_economy", "business", "first"),
        international=True,
        aliases=("united", "united airlines"),
    ),
    "AA": AirlineInfo(
        code="AA",
        name="American Airlines",
        price_multiplier=1.00,
        round_trip_discount=0.16,
        supported_cabins=("economy", "premium_economy", "business", "first"),
        international=True,
        aliases=("american", "american airlines"),
    ),
    "B6": AirlineInfo(
        code="B6",
        name="JetBlue Airways",
        price_multiplier=0.92,
        round_trip_discount=0.15,
        supported_cabins=("economy", "premium_economy", "business"),
        international=True,
        aliases=("jetblue", "jet blue", "jetblue airways"),
    ),
    "AS": AirlineInfo(
        code="AS",
        name="Alaska Airlines",
        price_multiplier=0.95,
        round_trip_discount=0.15,
        supported_cabins=("economy", "premium_economy", "first"),
        international=False,
        aliases=("alaska", "alaska airlines"),
    ),
    "WN": AirlineInfo(
        code="WN",
        name="Southwest Airlines",
        price_multiplier=0.88,
        round_trip_discount=0.12,
        supported_cabins=("economy", "premium_economy"),
        international=False,
        aliases=("southwest", "southwest airlines"),
    ),
    "BA": AirlineInfo(
        code="BA",
        name="British Airways",
        price_multiplier=1.10,
        round_trip_discount=0.20,
        supported_cabins=("economy", "premium_economy", "business", "first"),
        international=True,
        aliases=("british airways", "british"),
    ),
    "LH": AirlineInfo(
        code="LH",
        name="Lufthansa",
        price_multiplier=1.08,
        round_trip_discount=0.19,
        supported_cabins=("economy", "premium_economy", "business", "first"),
        international=True,
        aliases=("lufthansa",),
    ),
    "AF": AirlineInfo(
        code="AF",
        name="Air France",
        price_multiplier=1.07,
        round_trip_discount=0.18,
        supported_cabins=("economy", "premium_economy", "business", "first"),
        international=True,
        aliases=("air france", "airfrance"),
    ),
    "NH": AirlineInfo(
        code="NH",
        name="All Nippon Airways",
        price_multiplier=1.12,
        round_trip_discount=0.20,
        supported_cabins=("economy", "premium_economy", "business", "first"),
        international=True,
        aliases=("ana", "all nippon", "all nippon airways"),
    ),
    "AC": AirlineInfo(
        code="AC",
        name="Air Canada",
        price_multiplier=1.01,
        round_trip_discount=0.16,
        supported_cabins=("economy", "premium_economy", "business"),
        international=True,
        aliases=("air canada",),
    ),
    "SQ": AirlineInfo(
        code="SQ",
        name="Singapore Airlines",
        price_multiplier=1.15,
        round_trip_discount=0.18,
        supported_cabins=("economy", "premium_economy", "business", "first"),
        international=True,
        aliases=("singapore", "singapore airlines"),
    ),
    "EK": AirlineInfo(
        code="EK",
        name="Emirates",
        price_multiplier=1.14,
        round_trip_discount=0.18,
        supported_cabins=("economy", "premium_economy", "business", "first"),
        international=True,
        aliases=("emirates",),
    ),
}

CABIN_CLASS_MULTIPLIERS: dict[CabinClass, float] = {
    "economy": 1.00,
    "premium_economy": 1.55,
    "business": 3.10,
    "first": 4.80,
}

CABIN_CLASS_ALIASES: dict[str, CabinClass] = {
    "economy": "economy",
    "econ": "economy",
    "coach": "economy",
    "main": "economy",
    "main cabin": "economy",
    "standard": "economy",
    "y": "economy",
    "premium_economy": "premium_economy",
    "premium economy": "premium_economy",
    "premium": "premium_economy",
    "economy plus": "premium_economy",
    "comfort+": "premium_economy",
    "comfort plus": "premium_economy",
    "w": "premium_economy",
    "business": "business",
    "business class": "business",
    "biz": "business",
    "polaris": "business",
    "delta one": "business",
    "mint": "business",
    "j": "business",
    "c": "business",
    "first": "first",
    "first class": "first",
    "f": "first",
}

# Build reverse lookup maps for fast alias resolution (primary hub listed first wins city name).
_AIRPORT_ALIAS_MAP: dict[str, str] = {}
for _code, _info in AIRPORTS.items():
    _AIRPORT_ALIAS_MAP[_code.lower()] = _code
    _AIRPORT_ALIAS_MAP.setdefault(_info.city.lower(), _code)
    _AIRPORT_ALIAS_MAP.setdefault(_info.name.lower(), _code)
    for _alias in _info.aliases:
        _AIRPORT_ALIAS_MAP.setdefault(_alias.lower(), _code)

_AIRLINE_ALIAS_MAP: dict[str, str] = {}
for _code, _airline in AIRLINES.items():
    _AIRLINE_ALIAS_MAP[_code.lower()] = _code
    _AIRLINE_ALIAS_MAP[_airline.name.lower()] = _code
    for _alias in _airline.aliases:
        _AIRLINE_ALIAS_MAP[_alias.lower()] = _code


def resolve_airport(raw: str) -> AirportInfo | None:
    """Resolve an IATA airport code or city/airport name to AirportInfo."""
    cleaned = raw.strip()
    if not cleaned:
        return None
    upper = cleaned.upper()
    if upper in AIRPORTS:
        return AIRPORTS[upper]
    lower = cleaned.lower()
    if lower in _AIRPORT_ALIAS_MAP:
        return AIRPORTS[_AIRPORT_ALIAS_MAP[lower]]
    # Accept any valid 3-letter IATA code with deterministic fallback metadata.
    if len(upper) == 3 and upper.isalpha():
        digest = int(hashlib.sha256(upper.encode()).hexdigest()[:8], 16)
        lat = 25.0 + (digest % 2500) / 100.0
        lon = -120.0 + ((digest // 2500) % 5000) / 100.0
        return AirportInfo(
            code=upper,
            name=f"{upper} Airport",
            city=upper,
            country="US",
            timezone="UTC",
            lat=lat,
            lon=lon,
        )
    return None


def resolve_airline(raw: str | None) -> AirlineInfo | None:
    """Resolve an airline name or 2-letter IATA code to AirlineInfo."""
    if not raw or not raw.strip():
        return None
    cleaned = raw.strip().lower()
    if cleaned in ("any", "no preference", "none", "cheapest"):
        return None
    code = _AIRLINE_ALIAS_MAP.get(cleaned)
    if code:
        return AIRLINES[code]
    # Substring match for minor variations like "Delta Air".
    for alias, mapped_code in _AIRLINE_ALIAS_MAP.items():
        if len(alias) >= 4 and (alias in cleaned or cleaned in alias):
            return AIRLINES[mapped_code]
    return None


def resolve_cabin_class(raw: str | None) -> CabinClass | None:
    """Normalize a cabin class string to a canonical CabinClass."""
    if not raw or not raw.strip():
        return None
    cleaned = raw.strip().lower().replace("-", " ")
    if cleaned in ("any", "no preference", "none"):
        return None
    return CABIN_CLASS_ALIASES.get(cleaned)


def format_duration(minutes: int) -> str:
    """Format a duration in minutes as e.g. '2h 15m'."""
    if minutes < 0:
        return f"-{format_duration(abs(minutes))}"
    hours, rem = divmod(minutes, 60)
    return f"{hours}h {rem:02d}m"


def great_circle_km(origin: AirportInfo, destination: AirportInfo) -> float:
    """Compute haversine great-circle distance in kilometers between two airports."""
    radius_km = 6371.0
    lat1 = math.radians(origin.lat)
    lat2 = math.radians(destination.lat)
    dlat = math.radians(destination.lat - origin.lat)
    dlon = math.radians(destination.lon - origin.lon)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    )
    return 2 * radius_km * math.asin(min(1.0, math.sqrt(a)))


def _default_carriers_for_route(
    origin: AirportInfo, destination: AirportInfo
) -> list[str]:
    """Choose realistic carriers that operate a given route."""
    is_intl = origin.country != destination.country
    if not is_intl:
        if origin.country == "US":
            return ["DL", "UA", "AA", "B6", "AS", "WN"]
        return ["DL", "UA", "AA", "BA", "LH"]

    carriers = ["DL", "UA", "AA"]
    countries = {origin.country, destination.country}
    if "GB" in countries or "IE" in countries:
        carriers.append("BA")
    if "DE" in countries or "CH" in countries or "NL" in countries:
        carriers.append("LH")
    if "FR" in countries or "ES" in countries or "IT" in countries:
        carriers.append("AF")
    if "JP" in countries or "KR" in countries:
        carriers.append("NH")
    if "CA" in countries:
        carriers.append("AC")
    if "SG" in countries or "AU" in countries or "HK" in countries:
        carriers.append("SQ")
    if "AE" in countries:
        carriers.append("EK")
    if len(carriers) < 5:
        for extra in ("BA", "LH", "AF"):
            if extra not in carriers:
                carriers.append(extra)
                if len(carriers) == 5:
                    break
    return carriers


def _stable_hash_int(seed_text: str) -> int:
    """Return a deterministic positive integer derived from seed_text."""
    return int(hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:12], 16)


def generate_segment_flights(
    *,
    segment_index: int,
    origin: AirportInfo,
    destination: AirportInfo,
    departure_date: str,
    cabin_class: CabinClass = "economy",
    preferred_airline_code: str | None = None,
    earliest_departure_time: str | None = None,
) -> tuple[list[FlightOption], str | None]:
    """Generate realistic, deterministic candidate flights for a single segment.

    Returns:
        A tuple of (candidate_flights, unavailable_reason).
    """
    is_international = origin.country != destination.country
    distance_km = max(180.0, great_circle_km(origin, destination))

    # Realistic block time: cruise speed ~815 km/h + 38 minutes taxi/climb/descent.
    base_duration_minutes = int(round((distance_km / 815.0) * 60.0)) + 38
    # Round to nearest 5 minutes for realism.
    base_duration_minutes = max(55, int(round(base_duration_minutes / 5.0)) * 5)

    # Determine carriers to search.
    if preferred_airline_code:
        airline = AIRLINES.get(preferred_airline_code)
        if airline is None:
            return [], f"Airline '{preferred_airline_code}' is not in the schedule catalog."
        if is_international and not airline.international:
            return (
                [],
                f"{airline.name} ({airline.code}) does not operate international route "
                f"{origin.code} -> {destination.code}.",
            )
        if cabin_class not in airline.supported_cabins:
            supported = ", ".join(c.replace("_", " ") for c in airline.supported_cabins)
            return (
                [],
                f"{airline.name} ({airline.code}) does not offer {cabin_class.replace('_', ' ')} "
                f"class (available cabins: {supported}).",
            )
        carrier_codes = [airline.code]
    else:
        carrier_codes = [
            code
            for code in _default_carriers_for_route(origin, destination)
            if cabin_class in AIRLINES[code].supported_cabins
        ]
        if not carrier_codes:
            return (
                [],
                f"No carriers offer {cabin_class.replace('_', ' ')} class on "
                f"{origin.code} -> {destination.code}.",
            )

    dep_date_obj = datetime.date.fromisoformat(departure_date)
    origin_tz = ZoneInfo(origin.timezone)
    dest_tz = ZoneInfo(destination.timezone)

    earliest_minutes_of_day: int | None = None
    if earliest_departure_time:
        parts = earliest_departure_time.strip().split(":")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            earliest_minutes_of_day = int(parts[0]) * 60 + int(parts[1])

    # Four daily departure bands (early morning, midday, afternoon, evening)
    # so multi-leg same-day trips have realistic valid and invalid connections.
    base_slots_minutes = (
        (7 * 60 + 15, 11 * 60 + 45, 16 * 60 + 10, 20 * 60 + 0)
        if not is_international
        else (8 * 60 + 30, 14 * 60 + 0, 19 * 60 + 30)
    )

    # Base economy one-way fare from distance.
    base_economy_fare = 95.0 + distance_km * 0.088
    if is_international:
        base_economy_fare += 140.0

    # Mild seasonal/day-of-week factor (deterministic).
    day_factor = 1.08 if dep_date_obj.weekday() in (4, 6) else 1.00

    options: list[FlightOption] = []
    for carrier_idx, code in enumerate(carrier_codes):
        airline = AIRLINES[code]
        for slot_idx, slot_min in enumerate(base_slots_minutes):
            seed = _stable_hash_int(
                f"{origin.code}-{destination.code}-{departure_date}-{code}-{slot_idx}"
            )
            # Offset each airline's slot slightly (-30 to +45 min, 5-min increments).
            slot_offset = (((seed % 16) - 6) * 5) + (carrier_idx * 5)
            dep_min_of_day = max(5 * 60 + 30, min(22 * 60 + 45, slot_min + slot_offset))

            if (
                earliest_minutes_of_day is not None
                and dep_min_of_day < earliest_minutes_of_day
            ):
                continue

            dep_hour, dep_minute = divmod(dep_min_of_day, 60)
            dep_local = datetime.datetime(
                dep_date_obj.year,
                dep_date_obj.month,
                dep_date_obj.day,
                dep_hour,
                dep_minute,
                tzinfo=origin_tz,
            )

            # Slight realistic variation per flight (-10 to +15 min).
            duration_delta = ((seed // 17) % 6 - 2) * 5
            duration_minutes = max(50, base_duration_minutes + duration_delta)

            dep_utc = dep_local.astimezone(datetime.timezone.utc)
            arr_utc = dep_utc + datetime.timedelta(minutes=duration_minutes)
            arr_local = arr_utc.astimezone(dest_tz)

            # Slot demand multiplier (peak midday/evening slightly pricier).
            slot_price_factor = (0.94, 1.04, 1.08, 0.98)[slot_idx % 4]
            route_jitter = 0.95 + ((seed // 101) % 11) * 0.01
            cabin_mult = CABIN_CLASS_MULTIPLIERS[cabin_class]
            one_way_price = round(
                base_economy_fare
                * airline.price_multiplier
                * cabin_mult
                * day_factor
                * slot_price_factor
                * route_jitter,
                2,
            )

            flight_num = 100 + (seed % 8900)
            options.append(
                FlightOption(
                    segment_index=segment_index,
                    flight_number=f"{code} {flight_num}",
                    airline_code=code,
                    airline_name=airline.name,
                    origin=origin.code,
                    origin_name=origin.name,
                    destination=destination.code,
                    destination_name=destination.name,
                    departure_local=dep_local.isoformat(timespec="minutes"),
                    arrival_local=arr_local.isoformat(timespec="minutes"),
                    departure_utc=dep_utc.isoformat(timespec="minutes"),
                    arrival_utc=arr_utc.isoformat(timespec="minutes"),
                    departure_date_local=dep_local.date().isoformat(),
                    arrival_date_local=arr_local.date().isoformat(),
                    duration_minutes=duration_minutes,
                    cabin_class=cabin_class,
                    one_way_price_usd=one_way_price,
                    round_trip_discount_rate=airline.round_trip_discount,
                    is_international=is_international,
                )
            )

    if not options:
        reason = (
            f"No flights found for {origin.code} -> {destination.code} on {departure_date}"
            + (
                f" departing at or after {earliest_departure_time}"
                if earliest_departure_time
                else ""
            )
            + "."
        )
        return [], reason

    options.sort(key=lambda o: (o.departure_utc, o.one_way_price_usd))
    return options, None
