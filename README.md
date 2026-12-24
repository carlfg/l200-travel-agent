# travel-flight-agent

ADK 2.0 graph workflow agent for validating and optimizing **single (one-way)**, **round-trip**, and **multi-legged** flight schedules.

## Workflow Graph Architecture

Built with Google ADK 2.0 (`google.adk.Workflow`, `START`, `JoinNode`, `@node`, and conditional `Event(route=...)` edges):

```
START
  │
  ▼
route_model_tier  (Deterministic complexity router: fast vs. reasoning tier)
  ├── "fast"      ──► fast_intake_agent (FAST_MODEL)
  │                     └── check_intake_confidence
  │                           ├── "escalate" ──► complex_intake_agent
  │                           └── "continue" ──► guardrail_and_route
  └── "reasoning" ──► complex_intake_agent (REASONING_MODEL) ──► guardrail_and_route
  │
  ▼
guardrail_and_route   (Deterministic scope guardrail & segment validator/router)
  ├── "reject"   ──► reject_non_flight_request   (Only flight booking requests accepted)
  ├── "clarify"  ──► request_missing_details     (Prompts for missing/invalid flight fields)
  └── "schedule" ──► parallel fan-out:
                       ├── search_segment_options    (Per-segment airline & cabin search)
                       └── analyze_round_trip_pairs  (Detects round-trip & loop pairings)
                     │
                     ▼
                 join_flight_analysis            (ADK 2.0 JoinNode synchronization)
                     │
                     ▼
                 optimize_and_check_schedule     (Timezone-aware DP scheduler & RT optimizer)
                     ├── "feasible" ──► choose_preferred_airline_option  (HITL RequestInput)
                     │                    └── confirm_itinerary_booking  (HITL require_confirmation)
                     │                          └── format_itinerary_report
                     └── "conflict" ──► format_schedule_conflict
```

## Capabilities

- **Strict Flight-Only Scope:** Accepts only requests to book or check single (one-way), round-trip, or multi-legged flights. Rejects general questions, non-flight travel (hotels, rental cars, trains), and mixed flight + non-flight requests.
- **Per-Segment Preferences:** Each leg can independently specify a preferred airline (name or 2-letter IATA code) and cabin class (`economy`, `premium_economy`, `business`, or `first`).
- **Same-Airline Round-Trip Cost Optimization:** Automatically detects direct round-trip pairs (including opposite legs embedded in multi-leg itineraries) and closed-loop circle trips, applying same-airline round-trip discounts whenever airline preferences permit and it reduces total trip cost.
- **Timezone-Aware Schedule & Layover Checking:** Computes exact flight lengths across airport timezones, enforces chronological ordering and minimum connection times (45m domestic / 90m international), detects overlapping schedules, and reports exact same-day airport layover times between flights.
- **Structured JSON Logging & OTel Trace Correlation:** Emits Cloud-Logging-compatible single-line JSON logs (`app/app_utils/logging_config.py`) automatically correlated with active OpenTelemetry spans (`logging.googleapis.com/trace`, `spanId`, `trace_sampled`).
- **Defense-in-Depth PII Redaction:** Automatically detects and masks payment cards (Luhn-validated), SSNs, emails, phone numbers, passports, Known Traveler Numbers, labeled DOBs, loyalty numbers, and secrets (`app/app_utils/pii_redaction.py`) both **before LLM inference** (via ADK `BasePlugin.on_user_message_callback`) and inside **all structured logs**, while preserving IATA codes, flight numbers, dates, and prices.
- **Explicit Intent vs. Outcome Audit Logging:** `FlightObservabilityPlugin` (`app/app_utils/observability_plugin.py`) emits structured `request_received`, `intent_classified`, `schedule_evaluated`, and `invocation_outcome` audit records explicitly comparing parsed user intent against final workflow outcome and `fulfillment_status`.
- **History Compaction & Preference-Preserving Summarization:** Configures ADK `EventsCompactionConfig` with `FlightHistorySummarizer` (`app/app_utils/compaction.py`) to compact long sessions on a sliding window while preserving learned airline/cabin preferences and scrubbing PII.
- **Async Background Memory & Preferred Airline Highlighting (Option A):** `AirlinePreferenceMemoryPlugin` (`app/app_utils/memory_plugin.py`) learns user preferred airlines across turns, persists distilled preference profiles asynchronously via `asyncio.create_task()` to `VertexAiMemoryBankService` (or `InMemoryMemoryService` locally), hydrates preferences across new sessions, badges preferred airlines (`★ Your Preferred Airline`), and adds a side-by-side **"Your Preferred Airline Option"** comparison callout whenever another airline is cheaper.
- **Strategic Multi-Model Routing:** `route_model_tier` and `ModelRoutingPlugin` (`app/app_utils/model_routing.py`) dynamically route simple single/round-trip and out-of-scope prompts to `FAST_MODEL` (`gemini-2.5-flash`) and complex multi-leg, mixed-preference, or relative-date requests to `REASONING_MODEL` (`gemini-4-hydrogen`), with automatic fast-to-reasoning escalation via `check_intake_confidence`.
- **Explicit Human-in-the-Loop (HITL) Execution Pauses:** `App` enables `ResumabilityConfig(is_resumable=True)` with two native ADK 2.0 HITL pause gates (`app/app_utils/hitl.py`):
  - **`choose_preferred_airline_option` (`RequestInput`):** Pauses when a learned preferred airline costs more than the cheapest carrier so the traveler can choose `"lowest_cost"` or `"preferred_airline"` before finalizing.
  - **`confirm_itinerary_booking` (`@node(require_confirmation=...)`):** Pauses for explicit approval on high-value fares (`>= \$2,500`), First Class segments, or schedules with tight-connection / airport-change warnings.

## Project Structure

```
travel-flight-agent/
├── app/
│   ├── agent.py               # ADK 2.0 Workflow graph, root_agent, and App export
│   ├── models.py              # Pydantic schemas for requests, flights, layovers, results
│   ├── flight_catalog.py      # Airport metadata/timezones, airline profiles, schedule generator
│   ├── scheduler.py           # Round-trip analyzer & DP schedule/layover optimizer
│   ├── tools.py               # Deterministic guardrail normalization & segment search helpers
│   ├── nodes.py               # ADK 2.0 @node FunctionNodes and terminal report formatters
│   ├── fast_api_app.py        # FastAPI + A2A serving entrypoint
│   └── app_utils/
│       ├── a2a.py             # A2A protocol route wiring
│       ├── compaction.py      # Sliding-window EventsCompactionConfig & FlightHistorySummarizer
│       ├── hitl.py            # HITL confirmation thresholds & carrier selection helpers
│       ├── logging_config.py  # Structured JSON logging + OpenTelemetry trace correlation
│       ├── memory_plugin.py   # Async background memory persistence & airline preference learning
│       ├── model_routing.py   # Strategic fast/reasoning complexity router & ModelRoutingPlugin
│       ├── observability_plugin.py # ADK BasePlugin for pre-LLM PII scrubbing & intent/outcome audit logs
│       ├── pii_redaction.py   # Travel-safe PII/secret detection and masking
│       └── services.py        # Shared ADK session/artifact/memory services
├── tests/
│   ├── unit/                  # Catalog, scheduler, and full ADK 2.0 Workflow graph tests
│   ├── integration/           # Streaming & FastAPI/A2A E2E tests
│   └── eval/                  # Eval dataset and LLM-judge config
└── pyproject.toml
```

## Quick Start

1. Configure credentials in `.env` (either set `GOOGLE_CLOUD_PROJECT` for Vertex AI / Gemini Enterprise, or comment out the enterprise lines and set `GEMINI_API_KEY`).
2. Install dependencies:
   ```bash
   agents-cli install
   ```
3. Run the unit & workflow test suite:
   ```bash
   uv run pytest tests/unit
   ```
4. Run code quality checks:
   ```bash
   agents-cli lint
   ```
5. Launch the local playground or run a single prompt:
   ```bash
   agents-cli playground
   # or
   agents-cli run "Check a multi-leg flight on 2027-05-15 from SFO to DEN on United in economy and DEN to JFK on Delta in business"
   ```
