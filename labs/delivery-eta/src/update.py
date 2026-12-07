from src.benchmark import measure_http
from src.common import DAY, origin_of
from src.service import PredictionService, load_bundle
from src.train import calibrate, evaluate, fit, selection, write_bundle


def update_cycle(rows, initial_training, kind, stable_bundle, store, config, artifacts,
                 snapshot, code_version, data_checksums):
    origin, settings = origin_of(config), config["update"]
    as_of = origin + config["days"]["replay_end"] * DAY
    start = config["days"]["test_end"]
    new_training, train_counts = selection(rows, origin, start, settings["added_train_end"], as_of)
    calibration, cal_counts = selection(
        rows, origin, settings["added_train_end"], settings["calibration_end"], as_of,
    )
    gate, gate_counts = selection(
        rows, origin, settings["calibration_end"], settings["gate_end"], as_of,
    )
    model, transform = fit(kind, [*initial_training, *new_training], config["training"]["ridge_penalty"])
    model = calibrate(model, transform, calibration, config["training"]["interval_coverage"])
    write_bundle(artifacts / "v3", "v3", (model, transform), snapshot, code_version, data_checksums)
    v3 = load_bundle(artifacts / "v3", snapshot)
    active_eval = evaluate(*stable_bundle[:2], gate, config)
    candidate_eval = evaluate(model, transform, gate, config)
    old, new = active_eval["all"], candidate_eval["all"]
    quality_checks = {
        "mae": new["mae_hours"] <= settings["mae_max_hours"],
        "underestimate": new["underestimate_hours"] <= settings["underestimate_max_hours"],
        "coverage": new["coverage"] >= settings["coverage_min"],
        "width": new["mean_width_hours"] <= settings["width_max_hours"],
        "relative_mae": new["mae_hours"] - old["mae_hours"] <= settings["max_regression_hours"],
    }
    mode = "v3_indexed" if store.indexed else "v3_scan"
    http, raw = measure_http(PredictionService(v3, store), gate, config["service"], mode)
    service_checks = {
        "p95": http["p95_ms"] <= config["service"]["p95_budget_ms"],
        "no_errors": http["errors"] == 0,
        "no_degradation": http["degraded"] == 0,
        "load": all(run["offered_rps"] >= config["service"]["target_rps"] * 0.99 for run in http["runs"]),
    }
    accepted = all(quality_checks.values()) and all(service_checks.values())
    return {
        "decision": "admit_to_shadow" if accepted else "keep_current",
        "active_bundle": stable_bundle[2], "candidate_bundle": v3[2],
        "fit_initial_rows": len(initial_training),
        "periods": {"new_train": train_counts, "calibration": cal_counts, "gate": gate_counts},
        "quality": {"current": active_eval, "candidate": candidate_eval, "checks": quality_checks},
        "service": {**http, "checks": service_checks},
    }, raw
