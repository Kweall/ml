import argparse
from pathlib import Path

import numpy as np

from src.common import DAY, digest, load_config, origin_of, write_jsonl
from src.features import FeatureStore


def generate(config, target):
    parameters = config["generator"]
    origin = origin_of(config)
    day_count = config["days"]["replay_end"]
    warehouse_names = [f"wh-{i}" for i in range(parameters["warehouse_count"])]
    load_rng, order_rng, label_rng = [np.random.default_rng(s) for s in
                                    np.random.SeedSequence(config["seed"]).spawn(3)]
    events = []
    interval = parameters["warehouse_update_s"]
    for event_at in range(origin - 2 * interval, origin + day_count * DAY + interval, interval):
        for warehouse in warehouse_names:
            lag = int(load_rng.integers(parameters["warehouse_ingest_max_s"] + 1))
            events.append({
                "event_id": f"load-{len(events) + 1:06d}", "warehouse_id": warehouse,
                "event_at": event_at, "arrived_at": event_at + lag,
                "warehouse_load": round(float(load_rng.uniform(*parameters["warehouse_load"])), 6),
            })
    store = FeatureStore(events)
    orders, labels = [], []
    formula = parameters["eta_formula"]
    for day in range(day_count):
        n = config["orders_per_day"]
        event_offsets = np.sort(order_rng.integers(0, DAY - parameters["order_ingest_max_s"], size=n))
        rain_p = (parameters["rain_probability"] if day < parameters["shift_day"]
                  else parameters["rain_probability_after_shift"])
        for offset in event_offsets:
            warehouse = str(order_rng.choice(warehouse_names))
            event_at = origin + day * DAY + int(offset)
            decision_at = event_at + int(order_rng.integers(parameters["order_ingest_max_s"] + 1))
            load = store.lookup(warehouse, decision_at)
            if load is None:
                raise ValueError("Generator has no visible warehouse event")
            distance = round(float(order_rng.uniform(*parameters["distance_km"])), 4)
            rain = bool(order_rng.random() < rain_p)
            order_id = f"order-{len(orders) + 1:06d}"
            orders.append({
                "order_id": order_id, "customer_id": f"user-{int(order_rng.integers(5000)):04d}",
                "warehouse_id": warehouse, "event_at": event_at, "arrived_at": decision_at,
                "decision_at": decision_at, "distance_km": distance,
                "weather": "rain" if rain else "clear",
            })
            actual = (formula["intercept"] + formula["distance"] * distance
                      + formula["load"] * load + formula["rain"] * rain
                      + float(label_rng.normal(0, formula["noise_sd"])))
            actual = round(min(max(actual, parameters["eta_hours"][0]), parameters["eta_hours"][1]), 6)
            delivered_at = decision_at + round(actual * 3600)
            labels.append({
                "order_id": order_id, "delivery_hours": actual, "event_at": delivered_at,
                "arrived_at": delivered_at + int(label_rng.integers(parameters["label_ingest_max_s"] + 1)),
            })
    tables = {"orders": orders, "warehouse_events": events, "labels": labels}
    checksums = {}
    for name, rows in tables.items():
        path = target / f"{name}.jsonl"
        write_jsonl(path, rows)
        checksums[path.name] = {"rows": len(rows), "sha256": digest(path)}
    return tables, checksums


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("run/data"))
    args = parser.parse_args()
    generate(load_config(), args.output_dir)
