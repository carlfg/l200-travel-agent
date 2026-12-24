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

"""Round-trip optimization and timezone-aware multi-leg flight scheduling engine."""

from __future__ import annotations

import datetime
import itertools
from dataclasses import dataclass

from app.flight_catalog import AIRLINES, format_duration
from app.models import (
    FlightOption,
    FlightSearchBundle,
    LayoverDetail,
    LayoverStatus,
    PreferredAirlineComparison,
    RoundTripAnalysis,
    RoundTripOptimizationSummary,
    RoundTripPairCandidate,
    ScheduleEvaluationResult,
    ScheduledLeg,
    ValidatedFlightRequest,
)

DOMESTIC_MCT_MINUTES = 45
INTERNATIONAL_MCT_MINUTES = 90
AIRPORT_CHANGE_MCT_MINUTES = 150
CIRCLE_TRIP_DISCOUNT_FACTOR = 0.75
MAX_PAIR_COMBINATIONS = 128


def analyze_round_trip_opportunities(
    request: ValidatedFlightRequest,
) -> RoundTripAnalysis:
    """Identify direct round-trip pairs and circle-trip same-airline opportunities."""
    segments = request.segments
    used_indices: set[int] = set()
    direct_pairs: list[RoundTripPairCandidate] = []
    notes: list[str] = []

    for i, outbound in enumerate(segments):
        if i in used_indices:
            continue
        for j in range(i + 1, len(segments)):
            if j in used_indices:
                continue
            ret = segments[j]
            if outbound.origin == ret.destination and outbound.destination == ret.origin:
                used_indices.add(i)
                used_indices.add(j)

                pref_out = outbound.preferred_airline_code
                pref_ret = ret.preferred_airline_code

                if pref_out and pref_ret and pref_out != pref_ret:
                    note = (
                        f"Legs {i + 1} ({outbound.origin}->{outbound.destination}) and "
                        f"{j + 1} ({ret.origin}->{ret.destination}) form a round-trip route, "
                        f"but different preferred airlines were requested "
                        f"({pref_out} vs {pref_ret}); honoring per-segment preferences."
                    )
                    direct_pairs.append(
                        RoundTripPairCandidate(
                            outbound_segment_index=i,
                            return_segment_index=j,
                            origin=outbound.origin,
                            destination=outbound.destination,
                            same_airline_possible=False,
                            compatible_airline_codes=[],
                            conflicting_preferences_note=note,
                        )
                    )
                    notes.append(note)
                else:
                    compatible = [pref_out or pref_ret] if (pref_out or pref_ret) else []
                    direct_pairs.append(
                        RoundTripPairCandidate(
                            outbound_segment_index=i,
                            return_segment_index=j,
                            origin=outbound.origin,
                            destination=outbound.destination,
                            same_airline_possible=True,
                            compatible_airline_codes=compatible,
                        )
                    )
                    notes.append(
                        f"Identified round-trip pair: Leg {i + 1} "
                        f"({outbound.origin}->{outbound.destination}) and Leg {j + 1} "
                        f"({ret.origin}->{ret.destination})."
                    )
                break

    # Check if a 3+ leg closed loop (e.g. SFO -> ORD -> JFK -> SFO) is eligible
    # for a same-airline circle-trip fare discount.
    circle_trip_eligible = False
    circle_trip_airlines: list[str] = []
    if (
        len(segments) >= 3
        and segments[0].origin == segments[-1].destination
        and len(used_indices) < len(segments)
    ):
        explicit_airlines = {
            s.preferred_airline_code
            for s in segments
            if s.preferred_airline_code is not None
        }
        if len(explicit_airlines) <= 1:
            circle_trip_eligible = True
            circle_trip_airlines = sorted(explicit_airlines)
            notes.append(
                f"Closed-loop itinerary returning to {segments[0].origin} is eligible "
                "for same-airline circle-trip fare optimization."
            )

    return RoundTripAnalysis(
        direct_pairs=direct_pairs,
        circle_trip_eligible=circle_trip_eligible,
        circle_trip_compatible_airlines=circle_trip_airlines,
        notes=notes,
    )


@dataclass(frozen=True)
class _ConnectionCheck:
    gap_minutes: int
    same_day: bool
    airport_match: bool
    mct_minutes: int
    status: LayoverStatus


def _parse_utc(iso_str: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(iso_str)


def _check_connection(prev: FlightOption, curr: FlightOption) -> _ConnectionCheck:
    prev_arr = _parse_utc(prev.arrival_utc)
    curr_dep = _parse_utc(curr.departure_utc)
    gap_minutes = int((curr_dep - prev_arr).total_seconds() // 60)

    same_day = (
        prev.departure_date_local == curr.departure_date_local
        or prev.arrival_date_local == curr.departure_date_local
    )
    airport_match = prev.destination == curr.origin

    base_mct = (
        INTERNATIONAL_MCT_MINUTES
        if (prev.is_international or curr.is_international)
        else DOMESTIC_MCT_MINUTES
    )
    if not airport_match and same_day:
        mct = max(base_mct, AIRPORT_CHANGE_MCT_MINUTES)
        status: LayoverStatus = "airport_change"
    elif gap_minutes < base_mct:
        mct = base_mct
        status = "tight_connection"
    else:
        mct = base_mct
        status = "feasible"

    return _ConnectionCheck(
        gap_minutes=gap_minutes,
        same_day=same_day,
        airport_match=airport_match,
        mct_minutes=mct,
        status=status,
    )


@dataclass(frozen=True)
class _PricingPlan:
    label: str
    airline_locks: dict[int, str]
    discount_rates: dict[int, float]
    pricing_types: dict[int, str]
    paired_partners: dict[int, int]
    pair_descriptions: tuple[str, ...]


@dataclass
class _SolvedPlan:
    plan: _PricingPlan
    flights: list[FlightOption]
    total_cost: float
    tight_count: int
    same_day_layover_minutes: int
    total_flight_minutes: int


def _solve_plan_dp(
    options_per_segment: list[list[FlightOption]],
    plan: _PricingPlan,
    *,
    allow_tight: bool,
) -> _SolvedPlan | None:
    """Find the minimum-cost valid chronological flight sequence for a pricing plan."""
    num_segments = len(options_per_segment)
    filtered_per_seg: list[list[FlightOption]] = []
    for seg_idx, opts in enumerate(options_per_segment):
        locked_airline = plan.airline_locks.get(seg_idx)
        if locked_airline is not None:
            filtered = [o for o in opts if o.airline_code == locked_airline]
        else:
            filtered = list(opts)
        if not filtered:
            return None
        filtered_per_seg.append(filtered)

    # Objective tuple: (total_cost, tight_connections, same_day_layover_min, total_flight_min)
    Obj = tuple[float, int, int, int]
    dp: list[dict[int, tuple[Obj, int | None]]] = [{} for _ in range(num_segments)]

    for opt_idx, opt in enumerate(filtered_per_seg[0]):
        disc = plan.discount_rates.get(0, 0.0)
        eff_price = round(opt.one_way_price_usd * (1.0 - disc), 2)
        dp[0][opt_idx] = ((eff_price, 0, 0, opt.duration_minutes), None)

    for seg_idx in range(1, num_segments):
        prev_opts = filtered_per_seg[seg_idx - 1]
        curr_opts = filtered_per_seg[seg_idx]
        disc = plan.discount_rates.get(seg_idx, 0.0)

        for curr_idx, curr_opt in enumerate(curr_opts):
            eff_price = round(curr_opt.one_way_price_usd * (1.0 - disc), 2)
            best_entry: tuple[Obj, int | None] | None = None

            for prev_idx, (prev_obj, _) in dp[seg_idx - 1].items():
                prev_opt = prev_opts[prev_idx]
                conn = _check_connection(prev_opt, curr_opt)

                # Reject overlapping flights (next leg departs before previous arrives).
                if conn.gap_minutes < 0:
                    continue

                # Enforce minimum connection time for same-day or short overnight connections (<24h).
                needs_mct = conn.same_day or conn.gap_minutes < 24 * 60
                is_tight = needs_mct and conn.gap_minutes < conn.mct_minutes
                if is_tight and not allow_tight:
                    continue

                cand_obj: Obj = (
                    round(prev_obj[0] + eff_price, 2),
                    prev_obj[1] + (1 if is_tight else 0),
                    prev_obj[2] + (conn.gap_minutes if conn.same_day else 0),
                    prev_obj[3] + curr_opt.duration_minutes,
                )
                if best_entry is None or cand_obj < best_entry[0]:
                    best_entry = (cand_obj, prev_idx)

            if best_entry is not None:
                dp[seg_idx][curr_idx] = best_entry

        if not dp[seg_idx]:
            return None

    # Reconstruct optimal flight sequence.
    best_last_idx = min(dp[-1], key=lambda idx: dp[-1][idx][0])
    best_obj = dp[-1][best_last_idx][0]

    chosen: list[FlightOption] = []
    curr_idx: int | None = best_last_idx
    for seg_idx in range(num_segments - 1, -1, -1):
        assert curr_idx is not None
        chosen.append(filtered_per_seg[seg_idx][curr_idx])
        curr_idx = dp[seg_idx][curr_idx][1]
    chosen.reverse()

    return _SolvedPlan(
        plan=plan,
        flights=chosen,
        total_cost=best_obj[0],
        tight_count=best_obj[1],
        same_day_layover_minutes=best_obj[2],
        total_flight_minutes=best_obj[3],
    )


def _generate_pricing_plans(
    options_per_segment: list[list[FlightOption]],
    rt_analysis: RoundTripAnalysis,
) -> list[_PricingPlan]:
    """Generate candidate pricing plans (mixed one-way, paired RT, circle-trip)."""
    plans: list[_PricingPlan] = []

    # 1. Pure one-way baseline plan (always considered).
    plans.append(
        _PricingPlan(
            label="one_way_baseline",
            airline_locks={},
            discount_rates={},
            pricing_types={},
            paired_partners={},
            pair_descriptions=(),
        )
    )

    # 2. Direct round-trip pair plans.
    eligible_pairs = [p for p in rt_analysis.direct_pairs if p.same_airline_possible]
    if eligible_pairs:
        choices_per_pair: list[list[str | None]] = []
        for pair in eligible_pairs:
            out_opts = options_per_segment[pair.outbound_segment_index]
            ret_opts = options_per_segment[pair.return_segment_index]
            out_airlines = {o.airline_code for o in out_opts}
            ret_airlines = {o.airline_code for o in ret_opts}
            common = out_airlines & ret_airlines
            if pair.compatible_airline_codes:
                common &= set(pair.compatible_airline_codes)

            # Sort common airlines by best combined discounted one-way estimate.
            def _est_pair_cost(code: str, out_l=out_opts, ret_l=ret_opts) -> float:
                min_o = min(o.one_way_price_usd for o in out_l if o.airline_code == code)
                min_r = min(o.one_way_price_usd for o in ret_l if o.airline_code == code)
                disc = AIRLINES[code].round_trip_discount
                return (min_o + min_r) * (1.0 - disc)

            ranked_common = sorted(common, key=_est_pair_cost)[:4]
            choices_per_pair.append([None, *ranked_common])

        # Build bounded Cartesian combinations of pair airline choices.
        count = 0
        for combo in itertools.product(*choices_per_pair):
            if all(choice is None for choice in combo):
                continue
            locks: dict[int, str] = {}
            discounts: dict[int, float] = {}
            ptypes: dict[int, str] = {}
            partners: dict[int, int] = {}
            descs: list[str] = []

            for pair, airline_code in zip(eligible_pairs, combo, strict=True):
                if airline_code is None:
                    continue
                airline = AIRLINES[airline_code]
                i = pair.outbound_segment_index
                j = pair.return_segment_index
                locks[i] = airline_code
                locks[j] = airline_code
                discounts[i] = airline.round_trip_discount
                discounts[j] = airline.round_trip_discount
                ptypes[i] = "same_airline_round_trip"
                ptypes[j] = "same_airline_round_trip"
                partners[i] = j
                partners[j] = i
                descs.append(
                    f"Legs {i + 1} & {j + 1} ({pair.origin} <-> {pair.destination}) "
                    f"on {airline.name} ({airline.code}) — "
                    f"{int(round(airline.round_trip_discount * 100))}% round-trip discount"
                )

            plans.append(
                _PricingPlan(
                    label="paired_round_trip",
                    airline_locks=locks,
                    discount_rates=discounts,
                    pricing_types=ptypes,
                    paired_partners=partners,
                    pair_descriptions=tuple(descs),
                )
            )
            count += 1
            if count >= MAX_PAIR_COMBINATIONS:
                break

    # 3. Closed-loop same-airline circle-trip plans (e.g., SFO -> ORD -> JFK -> SFO).
    if rt_analysis.circle_trip_eligible and options_per_segment:
        common_all = set.intersection(
            *({o.airline_code for o in seg_opts} for seg_opts in options_per_segment)
        )
        if rt_analysis.circle_trip_compatible_airlines:
            common_all &= set(rt_analysis.circle_trip_compatible_airlines)

        for code in sorted(common_all):
            airline = AIRLINES[code]
            circle_disc = round(airline.round_trip_discount * CIRCLE_TRIP_DISCOUNT_FACTOR, 4)
            num_segs = len(options_per_segment)
            plans.append(
                _PricingPlan(
                    label=f"circle_trip_{code}",
                    airline_locks={idx: code for idx in range(num_segs)},
                    discount_rates={idx: circle_disc for idx in range(num_segs)},
                    pricing_types={idx: "same_airline_circle_trip" for idx in range(num_segs)},
                    paired_partners={},
                    pair_descriptions=(
                        f"All {num_segs} legs (closed-loop circle trip) on "
                        f"{airline.name} ({airline.code}) — "
                        f"{int(round(circle_disc * 100))}% same-airline round-trip loop discount",
                    ),
                )
            )

    return plans


def _diagnose_schedule_conflicts(
    search_bundle: FlightSearchBundle,
) -> list[str]:
    """Identify the exact consecutive leg pair(s) causing scheduling infeasibility."""
    reasons: list[str] = []
    segs = search_bundle.segment_results

    for seg_res in segs:
        if not seg_res.options:
            reasons.append(
                seg_res.unavailable_reason
                or f"Leg {seg_res.segment_index + 1} ({seg_res.origin} -> {seg_res.destination} "
                f"on {seg_res.departure_date}) has no matching flights."
            )
    if reasons:
        return reasons

    for idx in range(len(segs) - 1):
        prev_opts = segs[idx].options
        curr_opts = segs[idx + 1].options
        earliest_prev_arrival = min(prev_opts, key=lambda o: o.arrival_utc)
        latest_curr_departure = max(curr_opts, key=lambda o: o.departure_utc)
        conn = _check_connection(earliest_prev_arrival, latest_curr_departure)
        if conn.gap_minutes < 0:
            reasons.append(
                f"Scheduling conflict between Leg {idx + 1} "
                f"({segs[idx].origin}->{segs[idx].destination} on {segs[idx].departure_date}) "
                f"and Leg {idx + 2} "
                f"({segs[idx + 1].origin}->{segs[idx + 1].destination} on "
                f"{segs[idx + 1].departure_date}): the earliest Leg {idx + 1} flight "
                f"({earliest_prev_arrival.flight_number}) lands at "
                f"{earliest_prev_arrival.arrival_local}, which is after the latest Leg "
                f"{idx + 2} departure ({latest_curr_departure.flight_number} at "
                f"{latest_curr_departure.departure_local})."
            )

    if not reasons:
        reasons.append(
            "No valid chronological sequence of flights could be constructed across all "
            "requested segments without overlapping flight times."
        )
    return reasons


def _build_preferred_airline_comparison(
    *,
    search_bundle: FlightSearchBundle,
    rt_analysis: RoundTripAnalysis,
    options_per_segment: list[list[FlightOption]],
    best_legs: list[ScheduledLeg],
    best_total_cost: float,
    best_total_flight_formatted: str,
    best_rt_summary: RoundTripOptimizationSummary,
    learned_preferred_airlines: list[str],
) -> PreferredAirlineComparison | None:
    """Build an Option A highlight/comparison for the user's top learned preferred airline."""
    valid_learned = [code for code in learned_preferred_airlines if code in AIRLINES]
    if not valid_learned:
        return None

    top_code = valid_learned[0]
    airline = AIRLINES[top_code]
    seg_results = search_bundle.segment_results
    unlocked_indices = [
        seg.segment_index
        for seg in seg_results
        if seg.preferred_airline_code is None
    ]

    # Check if the optimal schedule already uses the preferred airline on all unlocked legs
    # (or on every leg when all legs were already requested on that carrier).
    already_all_preferred = all(leg.airline_code == top_code for leg in best_legs)
    already_unlocked_preferred = bool(unlocked_indices) and all(
        best_legs[idx].airline_code == top_code for idx in unlocked_indices
    )
    if already_all_preferred or already_unlocked_preferred:
        return PreferredAirlineComparison(
            airline_code=top_code,
            airline_name=airline.name,
            feasible=True,
            already_selected=True,
            total_cost_usd=best_total_cost,
            cost_difference_usd=0.0,
            round_trip_applied=best_rt_summary.applied,
            round_trip_savings_usd=best_rt_summary.total_savings_usd,
            total_flight_formatted=best_total_flight_formatted,
            note=(
                f"The lowest-cost feasible schedule already flies your preferred airline, "
                f"{airline.name} ({top_code})."
            ),
        )

    # If the user explicitly pinned every segment to other airlines, don't second-guess them.
    if not unlocked_indices:
        return None

    # Construct a comparison plan locking every unlocked segment to top_code while
    # preserving any explicit per-segment airline overrides and applying round-trip discounts.
    locks: dict[int, str] = {}
    for seg in seg_results:
        locks[seg.segment_index] = seg.preferred_airline_code or top_code

    discounts: dict[int, float] = {}
    ptypes: dict[int, str] = {}
    partners: dict[int, int] = {}
    descs: list[str] = []
    paired_indices: set[int] = set()

    for pair in rt_analysis.direct_pairs:
        i = pair.outbound_segment_index
        j = pair.return_segment_index
        if locks.get(i) == locks.get(j) and locks[i] in AIRLINES:
            pair_airline = AIRLINES[locks[i]]
            discounts[i] = pair_airline.round_trip_discount
            discounts[j] = pair_airline.round_trip_discount
            ptypes[i] = "same_airline_round_trip"
            ptypes[j] = "same_airline_round_trip"
            partners[i] = j
            partners[j] = i
            paired_indices.add(i)
            paired_indices.add(j)
            descs.append(
                f"Legs {i + 1} & {j + 1} ({pair.origin} <-> {pair.destination}) "
                f"on {pair_airline.name} ({pair_airline.code})"
            )

    if (
        rt_analysis.circle_trip_eligible
        and len(paired_indices) < len(seg_results)
        and len(set(locks.values())) == 1
    ):
        loop_code = next(iter(locks.values()))
        loop_airline = AIRLINES[loop_code]
        circle_disc = round(loop_airline.round_trip_discount * CIRCLE_TRIP_DISCOUNT_FACTOR, 4)
        for idx in range(len(seg_results)):
            discounts[idx] = circle_disc
            ptypes[idx] = "same_airline_circle_trip"
        descs.append(f"Closed-loop circle trip on {loop_airline.name} ({loop_code})")

    pref_plan = _PricingPlan(
        label=f"preferred_comparison_{top_code}",
        airline_locks=locks,
        discount_rates=discounts,
        pricing_types=ptypes,
        paired_partners=partners,
        pair_descriptions=tuple(descs),
    )

    solved = _solve_plan_dp(options_per_segment, pref_plan, allow_tight=False)
    if solved is None:
        solved = _solve_plan_dp(options_per_segment, pref_plan, allow_tight=True)

    if solved is None:
        return PreferredAirlineComparison(
            airline_code=top_code,
            airline_name=airline.name,
            feasible=False,
            already_selected=False,
            note=(
                f"Your preferred airline, {airline.name} ({top_code}), does not have "
                "a feasible schedule across all requested segments/cabins."
            ),
        )

    pref_legs: list[ScheduledLeg] = []
    legs_summary: list[str] = []
    raw_sum = 0.0
    learned_set = set(valid_learned)
    for idx, f in enumerate(solved.flights):
        disc = pref_plan.discount_rates.get(idx, 0.0)
        leg_price = round(f.one_way_price_usd * (1.0 - disc), 2)
        discount_usd = round(f.one_way_price_usd - leg_price, 2)
        raw_sum += f.one_way_price_usd
        pricing_type = pref_plan.pricing_types.get(idx, "one_way")
        partner_seg_idx = pref_plan.paired_partners.get(idx)
        pref_legs.append(
            ScheduledLeg(
                leg_number=idx + 1,
                segment_index=idx,
                flight_number=f.flight_number,
                airline_code=f.airline_code,
                airline_name=f.airline_name,
                origin=f.origin,
                origin_name=f.origin_name,
                destination=f.destination,
                destination_name=f.destination_name,
                departure_local=f.departure_local,
                arrival_local=f.arrival_local,
                duration_minutes=f.duration_minutes,
                duration_formatted=format_duration(f.duration_minutes),
                cabin_class=f.cabin_class,
                base_one_way_price_usd=f.one_way_price_usd,
                discount_usd=discount_usd,
                final_price_usd=leg_price,
                pricing_type=pricing_type,  # type: ignore[arg-type]
                paired_with_leg=(partner_seg_idx + 1) if partner_seg_idx is not None else None,
                is_learned_preferred_airline=f.airline_code in learned_set,
            )
        )
        legs_summary.append(
            f"Leg {idx + 1}: {f.origin} -> {f.destination} ({f.airline_name} `{f.flight_number}`, "
            f"{format_duration(f.duration_minutes)}, ${leg_price:,.2f})"
        )

    pref_layovers: list[LayoverDetail] = []
    layover_summary: list[str] = []
    for idx in range(len(solved.flights) - 1):
        prev_f = solved.flights[idx]
        curr_f = solved.flights[idx + 1]
        conn = _check_connection(prev_f, curr_f)
        if conn.same_day:
            pref_layovers.append(
                LayoverDetail(
                    after_leg=idx + 1,
                    before_leg=idx + 2,
                    same_day=True,
                    airport_code=prev_f.destination,
                    airport_name=prev_f.destination_name,
                    arrival_airport_code=prev_f.destination,
                    departure_airport_code=curr_f.origin,
                    layover_minutes=conn.gap_minutes,
                    layover_formatted=format_duration(conn.gap_minutes),
                    minimum_connection_minutes=conn.mct_minutes,
                    status=conn.status,
                )
            )
            layover_summary.append(
                f"Same-day layover at {prev_f.destination} "
                f"(between Leg {idx + 1} & Leg {idx + 2}): {format_duration(conn.gap_minutes)}"
            )

    cost_diff = round(solved.total_cost - best_total_cost, 2)
    rt_savings = round(max(0.0, raw_sum - solved.total_cost), 2)
    return PreferredAirlineComparison(
        airline_code=top_code,
        airline_name=airline.name,
        feasible=True,
        already_selected=False,
        total_cost_usd=solved.total_cost,
        cost_difference_usd=cost_diff,
        round_trip_applied=bool(pref_plan.pair_descriptions),
        round_trip_savings_usd=rt_savings,
        total_flight_minutes=solved.total_flight_minutes,
        total_flight_formatted=format_duration(solved.total_flight_minutes),
        legs=pref_legs,
        same_day_layovers=pref_layovers,
        legs_summary=legs_summary,
        same_day_layover_summary=layover_summary,
    )


def evaluate_and_optimize_schedule(
    search_bundle: FlightSearchBundle,
    rt_analysis: RoundTripAnalysis,
    *,
    learned_preferred_airlines: list[str] | None = None,
) -> ScheduleEvaluationResult:
    """Validate multi-leg timing/layovers and optimize total cost with round-trip fares."""
    learned_list = [
        code for code in (learned_preferred_airlines or []) if code in AIRLINES
    ]
    learned_set = set(learned_list)
    options_per_segment = [seg.options for seg in search_bundle.segment_results]

    if not options_per_segment or any(not opts for opts in options_per_segment):
        return ScheduleEvaluationResult(
            feasible=False,
            trip_type=search_bundle.trip_type,
            learned_preferred_airlines=learned_list,
            conflict_reasons=_diagnose_schedule_conflicts(search_bundle),
        )

    plans = _generate_pricing_plans(options_per_segment, rt_analysis)

    # Pass 1: strict feasibility (all connections meet Minimum Connection Time).
    solved_strict: list[_SolvedPlan] = []
    baseline_strict: _SolvedPlan | None = None
    for plan in plans:
        solved = _solve_plan_dp(options_per_segment, plan, allow_tight=False)
        if solved is not None:
            solved_strict.append(solved)
            if plan.label == "one_way_baseline":
                baseline_strict = solved

    used_relaxed_tight = False
    if solved_strict:
        best_solved = min(
            solved_strict,
            key=lambda s: (
                s.total_cost,
                s.tight_count,
                s.same_day_layover_minutes,
                s.total_flight_minutes,
            ),
        )
        baseline_solved = baseline_strict
    else:
        # Pass 2: allow tight non-overlapping connections (0 <= layover < MCT) with warnings.
        solved_relaxed: list[_SolvedPlan] = []
        baseline_relaxed: _SolvedPlan | None = None
        for plan in plans:
            solved = _solve_plan_dp(options_per_segment, plan, allow_tight=True)
            if solved is not None:
                solved_relaxed.append(solved)
                if plan.label == "one_way_baseline":
                    baseline_relaxed = solved
        if not solved_relaxed:
            return ScheduleEvaluationResult(
                feasible=False,
                trip_type=search_bundle.trip_type,
                conflict_reasons=_diagnose_schedule_conflicts(search_bundle),
            )
        used_relaxed_tight = True
        best_solved = min(
            solved_relaxed,
            key=lambda s: (
                s.tight_count,
                s.total_cost,
                s.same_day_layover_minutes,
                s.total_flight_minutes,
            ),
        )
        baseline_solved = baseline_relaxed

    # Build final ScheduledLeg list.
    scheduled_legs: list[ScheduledLeg] = []
    total_flight_minutes = 0
    for idx, flight in enumerate(best_solved.flights):
        disc_rate = best_solved.plan.discount_rates.get(idx, 0.0)
        final_price = round(flight.one_way_price_usd * (1.0 - disc_rate), 2)
        discount_usd = round(flight.one_way_price_usd - final_price, 2)
        pricing_type = best_solved.plan.pricing_types.get(idx, "one_way")
        partner_seg_idx = best_solved.plan.paired_partners.get(idx)

        total_flight_minutes += flight.duration_minutes
        scheduled_legs.append(
            ScheduledLeg(
                leg_number=idx + 1,
                segment_index=idx,
                flight_number=flight.flight_number,
                airline_code=flight.airline_code,
                airline_name=flight.airline_name,
                origin=flight.origin,
                origin_name=flight.origin_name,
                destination=flight.destination,
                destination_name=flight.destination_name,
                departure_local=flight.departure_local,
                arrival_local=flight.arrival_local,
                duration_minutes=flight.duration_minutes,
                duration_formatted=format_duration(flight.duration_minutes),
                cabin_class=flight.cabin_class,
                base_one_way_price_usd=flight.one_way_price_usd,
                discount_usd=discount_usd,
                final_price_usd=final_price,
                pricing_type=pricing_type,  # type: ignore[arg-type]
                paired_with_leg=(partner_seg_idx + 1) if partner_seg_idx is not None else None,
                is_learned_preferred_airline=flight.airline_code in learned_set,
            )
        )

    # Compute same-day layovers and collect warnings.
    same_day_layovers: list[LayoverDetail] = []
    warnings: list[str] = []
    total_same_day_layover_minutes = 0

    for idx in range(len(best_solved.flights) - 1):
        prev_f = best_solved.flights[idx]
        curr_f = best_solved.flights[idx + 1]
        conn = _check_connection(prev_f, curr_f)

        if conn.same_day:
            total_same_day_layover_minutes += conn.gap_minutes
            note: str | None = None
            if not conn.airport_match:
                note = (
                    f"Airport change required between Leg {idx + 1} (arrives {prev_f.destination}) "
                    f"and Leg {idx + 2} (departs {curr_f.origin})."
                )
                warnings.append(note)
            if conn.gap_minutes < conn.mct_minutes:
                tight_msg = (
                    f"Tight same-day connection at {prev_f.destination} between Leg {idx + 1} "
                    f"and Leg {idx + 2}: {format_duration(conn.gap_minutes)} "
                    f"(recommended minimum: {format_duration(conn.mct_minutes)})."
                )
                note = f"{note} {tight_msg}".strip() if note else tight_msg
                warnings.append(tight_msg)

            same_day_layovers.append(
                LayoverDetail(
                    after_leg=idx + 1,
                    before_leg=idx + 2,
                    same_day=True,
                    airport_code=prev_f.destination,
                    airport_name=prev_f.destination_name,
                    arrival_airport_code=prev_f.destination,
                    departure_airport_code=curr_f.origin,
                    layover_minutes=conn.gap_minutes,
                    layover_formatted=format_duration(conn.gap_minutes),
                    minimum_connection_minutes=conn.mct_minutes,
                    status=conn.status,
                    note=note,
                )
            )
        elif not conn.airport_match:
            warnings.append(
                f"Surface gap between Leg {idx + 1} (arrives {prev_f.destination}) "
                f"and Leg {idx + 2} (departs {curr_f.origin}) on a subsequent day."
            )

    if used_relaxed_tight:
        warnings.append(
            "No schedule met the standard Minimum Connection Time; showing the best "
            "non-overlapping schedule with tight connection warnings."
        )

    # Summarize round-trip cost optimization.
    total_cost = round(sum(leg.final_price_usd for leg in scheduled_legs), 2)
    one_way_baseline_usd = (
        baseline_solved.total_cost
        if baseline_solved is not None
        else round(sum(leg.base_one_way_price_usd for leg in scheduled_legs), 2)
    )
    rt_applied = bool(best_solved.plan.pair_descriptions)
    savings_vs_baseline = round(max(0.0, one_way_baseline_usd - total_cost), 2)
    raw_discount_sum = round(sum(leg.discount_usd for leg in scheduled_legs), 2)

    rt_notes: list[str] = []
    if rt_applied:
        rt_notes.append(
            f"Same-airline round-trip pricing applied, reducing fare by "
            f"${raw_discount_sum:,.2f} off one-way leg prices "
            f"(saving ${savings_vs_baseline:,.2f} vs. cheapest mixed-airline one-way schedule "
            f"of ${one_way_baseline_usd:,.2f})."
        )
    for pair in rt_analysis.direct_pairs:
        if pair.conflicting_preferences_note:
            rt_notes.append(pair.conflicting_preferences_note)

    rt_summary = RoundTripOptimizationSummary(
        applied=rt_applied,
        same_airline_pairs=list(best_solved.plan.pair_descriptions),
        one_way_baseline_usd=one_way_baseline_usd,
        optimized_total_usd=total_cost,
        total_savings_usd=savings_vs_baseline,
        notes=rt_notes,
    )

    total_flight_formatted = format_duration(total_flight_minutes)
    pref_comparison = _build_preferred_airline_comparison(
        search_bundle=search_bundle,
        rt_analysis=rt_analysis,
        options_per_segment=options_per_segment,
        best_legs=scheduled_legs,
        best_total_cost=total_cost,
        best_total_flight_formatted=total_flight_formatted,
        best_rt_summary=rt_summary,
        learned_preferred_airlines=learned_list,
    )

    return ScheduleEvaluationResult(
        feasible=True,
        trip_type=search_bundle.trip_type,
        legs=scheduled_legs,
        same_day_layovers=same_day_layovers,
        total_flight_minutes=total_flight_minutes,
        total_flight_formatted=total_flight_formatted,
        total_same_day_layover_minutes=total_same_day_layover_minutes,
        total_same_day_layover_formatted=format_duration(total_same_day_layover_minutes),
        total_cost_usd=total_cost,
        round_trip_summary=rt_summary,
        learned_preferred_airlines=learned_list,
        preferred_airline_comparison=pref_comparison,
        warnings=warnings,
        conflict_reasons=[],
    )
