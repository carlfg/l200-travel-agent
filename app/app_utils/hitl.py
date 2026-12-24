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

"""Human-in-the-Loop (HITL) approval policies and selection helpers."""

from __future__ import annotations

import os
from typing import Any

from app.flight_catalog import format_duration
from app.models import ScheduleEvaluationResult

DEFAULT_HITL_COST_THRESHOLD_USD = 2500.0
CARRIER_CHOICE_INTERRUPT_ID = "preferred_airline_choice"


def get_hitl_cost_threshold_usd() -> float:
    """Read the total fare threshold (USD) that triggers a human confirmation pause."""
    raw = os.getenv("HITL_COST_THRESHOLD_USD", "").strip()
    if raw:
        try:
            return float(raw)
        except ValueError:
            pass
    return DEFAULT_HITL_COST_THRESHOLD_USD


def get_confirmation_reasons(evaluation: ScheduleEvaluationResult) -> list[str]:
    """Return human-readable reasons why this itinerary requires explicit HITL approval."""
    reasons: list[str] = []
    threshold = get_hitl_cost_threshold_usd()

    if evaluation.total_cost_usd >= threshold:
        reasons.append(
            f"Total estimated fare (${evaluation.total_cost_usd:,.2f}) meets or exceeds "
            f"the ${threshold:,.2f} human-approval threshold."
        )

    if any(leg.cabin_class == "first" for leg in evaluation.legs):
        reasons.append("Itinerary includes a First Class segment requiring approval.")

    if evaluation.warnings:
        reasons.append(
            f"Itinerary has {len(evaluation.warnings)} scheduling warning(s) "
            "(tight connection or airport transfer) requiring traveler confirmation."
        )

    return reasons


def requires_booking_confirmation(node_input: Any) -> bool:
    """Predicate for ADK `@node(require_confirmation=...)` dynamic HITL pause."""
    if isinstance(node_input, ScheduleEvaluationResult):
        evaluation = node_input
    elif isinstance(node_input, dict):
        try:
            evaluation = ScheduleEvaluationResult.model_validate(node_input)
        except Exception:  # pylint: disable=broad-exception-caught
            return False
    else:
        return False

    if not evaluation.feasible:
        return False
    return bool(get_confirmation_reasons(evaluation))


def apply_carrier_choice(
    evaluation: ScheduleEvaluationResult,
    choice: str,
) -> ScheduleEvaluationResult:
    """Apply the user's HITL carrier choice ('lowest_cost' or 'preferred_airline')."""
    normalized = (
        "preferred_airline" if choice == "preferred_airline" else "lowest_cost"
    )
    pref = evaluation.preferred_airline_comparison

    if (
        normalized == "preferred_airline"
        and pref is not None
        and pref.feasible
        and pref.legs
        and pref.total_cost_usd is not None
    ):
        total_layover_min = sum(lo.layover_minutes for lo in pref.same_day_layovers)
        updated_pref = pref.model_copy(
            update={
                "already_selected": True,
                "note": (
                    f"Selected your preferred airline ({pref.airline_name} {pref.airline_code}) "
                    "per your confirmation."
                ),
            }
        )
        return evaluation.model_copy(
            update={
                "legs": pref.legs,
                "same_day_layovers": pref.same_day_layovers,
                "total_flight_minutes": pref.total_flight_minutes,
                "total_flight_formatted": pref.total_flight_formatted
                or format_duration(pref.total_flight_minutes),
                "total_same_day_layover_minutes": total_layover_min,
                "total_same_day_layover_formatted": format_duration(total_layover_min),
                "total_cost_usd": pref.total_cost_usd,
                "preferred_airline_comparison": updated_pref,
                "human_selected_option": "preferred_airline",
            }
        )

    return evaluation.model_copy(update={"human_selected_option": "lowest_cost"})
