import hashlib
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

from src.benchmark import percentiles
from src.common import DAY, origin_of, utc_text
from src.service import PredictionService, request_payload


@dataclass(frozen=True)
class Rollout:
    mode: str = "shadow"
    streak: int = 0


def assigned_canary(customer, share):
    bucket = int.from_bytes(hashlib.sha256(customer.encode("utf-8")).digest()[:8], "big")
    return bucket < share * 2**64


def measure_requests(records):
    n = len(records)
    return {
        "n": n, "errors": sum(row["status"] >= 500 for row in records),
        "degraded": sum(row["degraded"] for row in records),
        **percentiles([row["elapsed_ms"] for row in records]),
        "reasons": dict(Counter(row["reason"] for row in records if row["reason"])),
    }


def operational_failures(stats, rules, p95_budget):
    if not stats["n"]:
        return []
    failed = []
    if stats["errors"] / stats["n"] > rules["error_rate_limit"]:
        failed.append("technical_errors")
    if stats["degraded"] / stats["n"] > rules["degraded_rate_limit"]:
        failed.append("degraded_responses")
    if stats["p95_ms"] > p95_budget:
        failed.append("latency_p95")
    return failed


def decide(state, stable, candidate, rules, p95_budget):
    if state.mode == "stable":
        return state, "stable_after_rollback"
    if min(stable["n"], candidate["n"]) < rules["min_per_version"]:
        return Rollout(state.mode), "insufficient_data"
    stable_bad = operational_failures(stable, rules, p95_budget)
    candidate_bad = operational_failures(candidate, rules, p95_budget)
    if stable_bad:
        return Rollout(state.mode), "investigate_stable_or_shared"
    if state.mode == "shadow":
        if candidate_bad:
            return Rollout("shadow"), "hold_shadow"
        count = state.streak + 1
        if count >= rules["shadow_days"]:
            return Rollout("canary"), "start_canary"
        return Rollout("shadow", count), "healthy_shadow"
    if not candidate_bad:
        return Rollout("canary"), "hold_canary"
    if "latency_p95" in candidate_bad:
        return Rollout("stable"), "rollback_latency"
    count = state.streak + 1
    if count >= rules["consecutive_windows"]:
        return Rollout("stable"), "rollback"
    return Rollout("canary", count), "first_bad_canary_window"


def invoke(service, order, day, assigned):
    started = time.perf_counter_ns()
    status, payload = service.predict(request_payload(order))
    elapsed_ms = (time.perf_counter_ns() - started) / 1e6
    return {
        "day": day,
        "order_id": order["order_id"],
        "request_id": "eta-" + order["order_id"],
        "decision_at": order["decision_at"],
        "assigned_version": assigned,
        "served_version": service.identity["version"],
        "bundle": service.identity,
        "status": status,
        "elapsed_ms": elapsed_ms,
        "degraded": payload.get("degraded", False),
        "reason": payload.get("reason") or payload.get("error"),
        "eta_hours": payload.get("eta_hours"),
        "interval90_hours": payload.get("interval90_hours"),
    }


def replay(rows, store, stable_bundle, candidate_bundle, config):
    settings = config["release"]
    start, stop = config["days"]["test_end"], config["days"]["replay_end"]
    p95_limit = config["service"]["p95_budget_ms"]
    stable = PredictionService(stable_bundle, store)
    candidate = PredictionService(candidate_bundle, store)
    corrupted = PredictionService(candidate_bundle, store, lookup=lambda warehouse, at: 1.7)
    events, served, shadow = [], [], []
    blocks = defaultdict(list)
    for row in rows:
        if start <= row["day"] < stop:
            blocks[row["day"]].append(row)
    reference_rain = sum(row["x"][2] for row in rows if row["day"] < start)
    reference_rain /= sum(row["day"] < start for row in rows)
    state, drift_streak = Rollout(), 0
    for day, batch in sorted(blocks.items()):
        if not batch:
            continue
        scheduled_fault = day - start in settings["fault_replay_days"]
        service_v2 = corrupted if scheduled_fault else candidate
        stable_records, candidate_records = [], []
        for row in batch:
            order = row["order"]
            to_canary = state.mode == "canary" and assigned_canary(order["customer_id"], settings["canary_share"])
            if to_canary:
                record = invoke(service_v2, order, day, "v2")
                candidate_records.append(record)
            else:
                record = invoke(stable, order, day, "v1")
                stable_records.append(record)
            served.append(record)
            if state.mode == "shadow":
                observation = invoke(service_v2, order, day, "v1")
                candidate_records.append(observation)
                shadow.append(observation)
        stats_v1, stats_v2 = measure_requests(stable_records), measure_requests(candidate_records)
        next_state, action = decide(state, stats_v1, stats_v2, settings, p95_limit)

        rain_rate = float(sum(row["x"][2] for row in batch) / len(batch))
        exceeds = abs(rain_rate - reference_rain) >= settings["rain_drift_min_delta"]
        drift_streak = drift_streak + 1 if exceeds else 0
        alert = drift_streak == settings["rain_drift_consecutive_days"]
        events.append({
            "day": day, "window_end_utc": utc_text(origin_of(config) + (day + 1) * DAY),
            "from_mode": state.mode, "to_mode": next_state.mode, "action": action,
            "candidate_share_before": settings["canary_share"] if state.mode == "canary" else 0,
            "candidate_share_after": settings["canary_share"] if next_state.mode == "canary" else 0,
            "fault_injected": scheduled_fault, "v1": stats_v1, "v2": stats_v2,
            "v2_observation_mode": "shadow" if state.mode == "shadow" else "served",
            "v2_breaches": operational_failures(stats_v2, settings, p95_limit),
            "bad_window_streak_after": next_state.streak if next_state.mode == "canary" else 0,
            "rain_monitor": {"n": len(batch), "ref": reference_rain, "observed": rain_rate,
                             "streak": drift_streak, "alert": alert,
                             "action": "check_inputs_and_wait_for_labels" if alert else None},
            "bundles": {"stable": stable.identity, "candidate": candidate.identity},
            "restored_bundle": stable.identity if action.startswith("rollback") else None,
        })
        state = next_state
    return events, served, shadow
