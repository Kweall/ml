import math
from pathlib import Path

import numpy as np

from src.common import DAY, MATURITY, digest, origin_of, utc_text, write_json
from src.features import FEATURES, FeatureStore, feature_values


MODEL_KINDS = ("median", "ridge", "interactions")


def cohort_number(decision_at, origin):
    return (decision_at - origin) // DAY


def cohort_mature(day, as_of, origin):
    return origin + (day + 1) * DAY + MATURITY <= as_of


def prepare(tables, config):
    origin = origin_of(config)
    store = FeatureStore(tables["warehouse_events"])
    labels = {row["order_id"]: row for row in tables["labels"]}
    rows = []
    for order in tables["orders"]:
        at = order["decision_at"]
        if not order["event_at"] <= order["arrived_at"] <= at:
            raise ValueError("Order is unavailable at prediction time")
        load = store.lookup(order["warehouse_id"], at)
        if load is None:
            raise ValueError("Missing as-of warehouse load")
        label = labels[order["order_id"]]
        rows.append({
            "order": order, "day": cohort_number(at, origin),
            "x": feature_values(order, load), "y": label["delivery_hours"],
            "label_arrived_at": label["arrived_at"],
        })
    return rows


def selection(rows, origin, start, end, as_of):
    period = [row for row in rows if start <= row["day"] < end]
    included = [row for row in period if cohort_mature(row["day"], as_of, origin)
                and row["label_arrived_at"] <= as_of]
    counts = {
        "start": utc_text(origin + start * DAY), "end_exclusive": utc_text(origin + end * DAY),
        "snapshot": utc_text(as_of), "total": len(period), "included": len(included),
        "excluded_immature": sum(not cohort_mature(row["day"], as_of, origin) for row in period),
        "excluded_late_labels": sum(cohort_mature(row["day"], as_of, origin)
                                    and row["label_arrived_at"] > as_of for row in period),
    }
    return included, counts


def basis(values, kind):
    distance, load, rain = values
    if kind == "interactions":
        return distance, load, rain, distance ** 2, load ** 2, distance * load, distance * rain, load * rain
    return values


def fit(kind, rows, penalty):
    target = np.array([row["y"] for row in rows])
    fallback = float(np.median(target))
    if kind == "median":
        return {"kind": kind, "intercept": fallback, "weights": [], "fallback_hours": fallback}, {
            "features": list(FEATURES), "mean": [], "scale": [],
        }
    matrix = np.array([basis(row["x"], kind) for row in rows])
    mean, scale = matrix.mean(axis=0), matrix.std(axis=0)
    scale[scale == 0] = 1
    x = (matrix - mean) / scale
    intercept = float(target.mean())
    coefficients = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ (target - intercept))
    return {"kind": kind, "intercept": intercept, "weights": coefficients.tolist(),
            "fallback_hours": fallback}, {"features": list(FEATURES), "mean": mean.tolist(),
                                         "scale": scale.tolist()}


def estimate(model, transform, values):
    if values is None:
        return model["fallback_hours"]
    terms = basis(values, model["kind"])
    raw = model["intercept"] + sum(weight * (term - mean) / scale
                                   for weight, term, mean, scale in zip(
                                       model["weights"], terms, transform["mean"], transform["scale"]))
    return min(max(raw, 1.0), 168.0)


def estimates(model, transform, rows):
    return np.array([estimate(model, transform, row["x"]) for row in rows])


def interval(model, prediction, fallback=False):
    radius = model["fallback_radius"] if fallback else model["radius"]
    return max(1.0, prediction - radius), min(168.0, prediction + radius)


def calibrate(model, transform, rows, coverage):
    y = np.array([row["y"] for row in rows])
    predictions = estimates(model, transform, rows)

    def radius(errors):
        rank = min(len(errors), math.ceil((len(errors) + 1) * coverage))
        return float(np.sort(errors)[rank - 1])

    return {**model, "radius": radius(np.abs(y - predictions)),
            "fallback_radius": radius(np.abs(y - model["fallback_hours"]))}


def metrics(y, predictions, intervals):
    errors = y - predictions
    lower, upper = np.asarray(intervals).T
    return {
        "n": int(len(y)),
        "mae_hours": float(np.abs(errors).mean()),
        "underestimate_hours": float(np.maximum(errors, 0).mean()),
        "underestimated": int(np.count_nonzero(errors > 0)),
        "underestimate_rate": float((errors > 0).mean()),
        "coverage": float(((lower <= y) & (y <= upper)).mean()),
        "mean_width_hours": float((upper - lower).mean()),
    }


def evaluate(model, transform, rows, config):
    y = np.array([row["y"] for row in rows])
    predictors = estimates(model, transform, rows)
    bounds = np.array([interval(model, value) for value in predictors])
    x = np.array([row["x"] for row in rows])
    masks = {
        "all": np.ones(len(rows), dtype=bool),
        "far": x[:, 0] >= config["training"]["far_route_km"],
        "rain": x[:, 2] == 1,
        "high_load": x[:, 1] >= config["training"]["high_load"],
    }
    return {name: metrics(y[mask], predictors[mask], bounds[mask]) if mask.any() else {"n": 0}
            for name, mask in masks.items()}


def paired_day_bootstrap(base, candidate, rows, config):
    y = np.array([row["y"] for row in rows])
    difference = np.abs(y - candidate) - np.abs(y - base)
    days = np.array([row["day"] for row in rows])
    blocks, block_ids = np.unique(days, return_inverse=True)
    totals = np.bincount(block_ids, weights=difference)
    sizes = np.bincount(block_ids)
    rng = np.random.default_rng(config["seed"])
    samples = rng.integers(len(blocks), size=(config["training"]["bootstrap_repeats"], len(blocks)))
    changes = totals[samples].sum(axis=1) / sizes[samples].sum(axis=1)
    return {"delta_hours": float(difference.mean()), "ci95_hours": np.quantile(changes, [0.025, 0.975]).tolist(),
            "unit": "UTC prediction day", "blocks": len(blocks), "repeats": len(samples)}


def train(rows, config):
    origin, days, settings = origin_of(config), config["days"], config["training"]
    train_end, valid_end, test_end = (days[key] for key in ("train_end", "valid_end", "test_end"))
    calibration_day = settings["validation_calibration_start"]
    fit_rows, fit_count = selection(rows, origin, 0, train_end, origin + train_end * DAY)
    validation, valid_count = selection(rows, origin, train_end, calibration_day, origin + valid_end * DAY)
    calibration, cal_count = selection(rows, origin, calibration_day, valid_end, origin + valid_end * DAY)
    test, test_count = selection(rows, origin, valid_end, test_end, origin + test_end * DAY)
    candidates = {kind: fit(kind, fit_rows, settings["ridge_penalty"]) for kind in MODEL_KINDS}
    y = np.array([row["y"] for row in validation])
    ranking = {kind: float(np.abs(y - estimates(*params, validation)).mean())
               for kind, params in candidates.items()}
    chosen = MODEL_KINDS[0]
    for candidate in MODEL_KINDS[1:]:
        if ranking[chosen] - ranking[candidate] >= settings["complexity_gain_hours"]:
            chosen = candidate
    bundles = {}
    for version, kind in (("v1", "median"), ("v2", chosen)):
        model, transform = candidates[kind]
        bundles[version] = calibrate(model, transform, calibration, settings["interval_coverage"]), transform
    base, candidate = [estimates(*bundles[version], test) for version in ("v1", "v2")]
    report = {
        "splits": {"train": fit_count, "validation_selection": valid_count,
                   "validation_calibration": cal_count, "test": test_count},
        "validation_mae": ranking, "chosen": chosen,
        "test": {version: evaluate(*params, test, config) for version, params in bundles.items()},
        "paired_delta": paired_day_bootstrap(base, candidate, test, config),
    }
    return bundles, report, fit_rows, test


def write_bundle(path: Path, version, fitted, events_path, code_version, data_checksums):
    model, transform = fitted
    write_json(path / "model.json", model)
    write_json(path / "transform.json", transform)
    manifest = {
        "version": version,
        "code_version": code_version,
        "features": list(FEATURES),
        "data": {"training_files": data_checksums, "warehouse_sha256": digest(events_path)},
        "model_sha256": digest(path / "model.json"), "transform_sha256": digest(path / "transform.json"),
    }
    write_json(path / "manifest.json", manifest)
