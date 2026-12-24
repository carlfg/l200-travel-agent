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

"""Flight search and schedule-check helper tools for travel-flight-agent."""

from __future__ import annotations

import datetime

from app.flight_catalog import (
    AIRLINES,
    generate_segment_flights,
    resolve_airline,
    resolve_airport,
    resolve_cabin_class,
)
from app.models import (
    FlightRequestAnalysis,
    FlightSearchBundle,
    GuardrailOutcome,
    NormalizedSegment,
    SegmentSearchResult,
    ValidatedFlightRequest,
)


def validate_and_normalize_request(analysis: FlightRequestAnalysis) -> GuardrailOutcome:
    """Apply deterministic scope guardrails and normalize flight segments.

    Only accepts requests asking solely to book single (one-way), round-trip,
    or multi-legged flights. Any non-flight request or mixed request is rejected.
    """
    if (
        not analysis.is_flight_booking_request
        or analysis.contains_non_flight_request
        or bool(analysis.non_flight_topics)
        or analysis.trip_type == "unsupported"
    ):
        topics = ", ".join(analysis.non_flight_topics)
        reason = analysis.refusal_reason or (
            f"Request includes unsupported non-flight topic(s): {topics}."
            if topics
            else "Only single, round-trip, or multi-legged flight booking requests are accepted."
        )
        return GuardrailOutcome(status="reject", reason=reason)

    issues: list[str] = list(analysis.missing_details)
    if not analysis.segments:
        issues.append(
            "Please provide at least one flight segment with origin, destination, and departure date."
        )
        return GuardrailOutcome(
            status="clarify",
            reason="Missing flight itinerary details.",
            issues=issues,
        )

    if analysis.trip_type == "round_trip" and len(analysis.segments) < 2:
        issues.append(
            "A round-trip flight requires both an outbound leg and a return leg with departure dates."
        )

    neutral_preferences = {"any", "no preference", "none", "cheapest", "unspecified"}
    normalized: list[NormalizedSegment] = []
    parsed_dates: list[datetime.date] = []

    for idx, seg in enumerate(analysis.segments):
        leg_label = f"Leg {idx + 1}"
        origin_info = resolve_airport(seg.origin)
        dest_info = resolve_airport(seg.destination)

        if origin_info is None:
            issues.append(f"{leg_label}: could not recognize origin airport/city '{seg.origin}'.")
        if dest_info is None:
            issues.append(
                f"{leg_label}: could not recognize destination airport/city '{seg.destination}'."
            )
        if origin_info and dest_info and origin_info.code == dest_info.code:
            issues.append(
                f"{leg_label}: origin and destination cannot be the same airport ({origin_info.code})."
            )

        dep_date_str = (seg.departure_date or "").strip()
        dep_date_obj: datetime.date | None = None
        if not dep_date_str:
            issues.append(f"{leg_label}: missing departure date (expected YYYY-MM-DD).")
        else:
            try:
                dep_date_obj = datetime.date.fromisoformat(dep_date_str)
            except ValueError:
                issues.append(
                    f"{leg_label}: invalid departure date '{dep_date_str}' (expected YYYY-MM-DD)."
                )

        if dep_date_obj is not None:
            if parsed_dates and dep_date_obj < parsed_dates[-1]:
                issues.append(
                    f"{leg_label}: departure date ({dep_date_obj.isoformat()}) is earlier than "
                    f"Leg {idx}'s departure date ({parsed_dates[-1].isoformat()})."
                )
            parsed_dates.append(dep_date_obj)

        airline_code: str | None = None
        airline_name: str | None = None
        raw_airline = (seg.preferred_airline or "").strip()
        if raw_airline and raw_airline.lower() not in neutral_preferences:
            resolved_airline = resolve_airline(raw_airline)
            if resolved_airline is None:
                supported = ", ".join(
                    f"{info.name} ({code})" for code, info in AIRLINES.items()
                )
                issues.append(
                    f"{leg_label}: unrecognized airline preference '{seg.preferred_airline}'. "
                    f"Supported airlines: {supported}."
                )
            else:
                airline_code = resolved_airline.code
                airline_name = resolved_airline.name

        cabin_explicit = False
        cabin_class = "economy"
        raw_cabin = (seg.preferred_cabin_class or "").strip() if seg.preferred_cabin_class else ""
        if raw_cabin and raw_cabin.lower() not in neutral_preferences:
            resolved_cabin = resolve_cabin_class(raw_cabin)
            if resolved_cabin is None:
                issues.append(
                    f"{leg_label}: unsupported cabin class '{seg.preferred_cabin_class}'. "
                    "Choose from economy, premium_economy, business, or first."
                )
            else:
                cabin_class = resolved_cabin
                cabin_explicit = True

        earliest_time = seg.earliest_departure_time
        if earliest_time is not None and earliest_time.strip():
            parts = earliest_time.strip().split(":")
            if not (
                len(parts) == 2
                and parts[0].isdigit()
                and parts[1].isdigit()
                and 0 <= int(parts[0]) <= 23
                and 0 <= int(parts[1]) <= 59
            ):
                issues.append(
                    f"{leg_label}: invalid earliest_departure_time '{earliest_time}' "
                    "(expected 24-hour HH:MM)."
                )
            else:
                earliest_time = f"{int(parts[0]):02d}:{int(parts[1]):02d}"
        else:
            earliest_time = None

        if origin_info and dest_info and dep_date_obj is not None:
            normalized.append(
                NormalizedSegment(
                    segment_index=idx,
                    origin=origin_info.code,
                    origin_name=origin_info.name,
                    origin_timezone=origin_info.timezone,
                    destination=dest_info.code,
                    destination_name=dest_info.name,
                    destination_timezone=dest_info.timezone,
                    departure_date=dep_date_obj.isoformat(),
                    preferred_airline_code=airline_code,
                    preferred_airline_name=airline_name,
                    preferred_cabin_class=cabin_class,  # type: ignore[arg-type]
                    cabin_class_explicit=cabin_explicit,
                    earliest_departure_time=earliest_time,
                )
            )

    if issues or len(normalized) != len(analysis.segments):
        return GuardrailOutcome(
            status="clarify",
            reason="Some flight booking details are missing or invalid.",
            issues=issues,
        )

    # Canonicalize trip type from actual normalized segments.
    if len(normalized) == 1:
        canonical_trip_type = "one_way"
    elif (
        len(normalized) == 2
        and normalized[0].origin == normalized[1].destination
        and normalized[0].destination == normalized[1].origin
    ):
        canonical_trip_type = "round_trip"
    else:
        canonical_trip_type = "multi_leg"

    return GuardrailOutcome(
        status="schedule",
        validated_request=ValidatedFlightRequest(
            trip_type=canonical_trip_type,  # type: ignore[arg-type]
            segments=normalized,
        ),
    )


def search_all_segments(request: ValidatedFlightRequest) -> FlightSearchBundle:
    """Look up candidate flights for every validated segment."""
    segment_results: list[SegmentSearchResult] = []
    for seg in request.segments:
        origin_info = resolve_airport(seg.origin)
        dest_info = resolve_airport(seg.destination)
        if origin_info is None or dest_info is None:
            segment_results.append(
                SegmentSearchResult(
                    segment_index=seg.segment_index,
                    origin=seg.origin,
                    destination=seg.destination,
                    departure_date=seg.departure_date,
                    preferred_airline_code=seg.preferred_airline_code,
                    preferred_cabin_class=seg.preferred_cabin_class,
                    options=[],
                    unavailable_reason=(
                        f"Could not resolve airport metadata for {seg.origin} -> {seg.destination}."
                    ),
                )
            )
            continue

        options, unavailable_reason = generate_segment_flights(
            segment_index=seg.segment_index,
            origin=origin_info,
            destination=dest_info,
            departure_date=seg.departure_date,
            cabin_class=seg.preferred_cabin_class,
            preferred_airline_code=seg.preferred_airline_code,
            earliest_departure_time=seg.earliest_departure_time,
        )
        segment_results.append(
            SegmentSearchResult(
                segment_index=seg.segment_index,
                origin=seg.origin,
                destination=seg.destination,
                departure_date=seg.departure_date,
                preferred_airline_code=seg.preferred_airline_code,
                preferred_cabin_class=seg.preferred_cabin_class,
                options=options,
                unavailable_reason=unavailable_reason,
            )
        )

    return FlightSearchBundle(
        trip_type=request.trip_type,
        segment_results=segment_results,
    )
