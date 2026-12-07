import http.client
import json
import tempfile
import unittest
from pathlib import Path

from data.generate import generate
from src.common import DAY, MATURITY, load_config, write_jsonl
from src.features import FEATURES, FeatureStore
from src.monitor import delayed_quality
from src.replay import Rollout, assigned_canary, decide, replay
from src.service import PredictionService, load_bundle, running_server
from src.train import cohort_mature, estimate, fit, prepare, selection, write_bundle


def warehouse_event(event_id, event_at, arrived_at, load):
    return {"event_id": event_id, "warehouse_id": "wh-0", "event_at": event_at,
            "arrived_at": arrived_at, "warehouse_load": load}


def fitted_bundle(kind="median"):
    model, transform = fit(kind, [{"x": (100, 0.1, 0), "y": 24.0},
                                 {"x": (350, 0.8, 1), "y": 46.0},
                                 {"x": (800, 0.6, 0), "y": 56.0}], 1)
    return {**model, "radius": 4.9, "fallback_radius": 20.0}, transform


class TemporalTests(unittest.TestCase):
    def test_future_and_late_features_do_not_change_history(self):
        baseline = [warehouse_event("a", 10, 11, 0.2)]
        additions = [warehouse_event("late", 12, 20, 0.9),
                     warehouse_event("future", 18, 19, 0.7),
                     warehouse_event("older", 9, 21, 0.1)]
        order = {"order_id": "o", "customer_id": "u", "warehouse_id": "wh-0",
                 "decision_at": 15, "distance_km": 160.0, "weather": "clear"}
        model, transform = fitted_bundle("ridge")
        for indexed in (True, False):
            old = PredictionService((model, transform, {"version": "v2"}), FeatureStore(baseline, indexed))
            new = PredictionService((model, transform, {"version": "v2"}),
                                    FeatureStore([*baseline, *additions], indexed))
            self.assertEqual(old.predict(order), new.predict(order))
            self.assertEqual(new.lookup("wh-0", 18), 0.2)
            self.assertEqual(new.lookup("wh-0", 19), 0.7)
            self.assertEqual(new.lookup("wh-0", 21), 0.7)

    def test_maturity_checks_both_day_boundary_and_label_arrival(self):
        cutoff = DAY + MATURITY
        self.assertFalse(cohort_mature(0, cutoff - 1, 0))
        self.assertTrue(cohort_mature(0, cutoff, 0))
        included, counts = selection([{"day": 0, "label_arrived_at": cutoff + 1}], 0, 0, 1, cutoff)
        self.assertEqual(included, [])
        self.assertEqual(counts["excluded_late_labels"], 1)
        cohort, summary = delayed_quality(
            [{"day": 0, "served_version": "v1", "order_id": "x", "status": 200,
              "eta_hours": 20, "interval90_hours": [10, 30]}],
            [{"order_id": "x", "arrived_at": 1, "delivery_hours": 22}], cutoff - 1, 0,
        )
        self.assertEqual(cohort[0]["status"], "immature")
        self.assertEqual(cohort[0]["label_coverage"], 1)
        self.assertEqual(summary["n_scored"], 0)


class ServiceTests(unittest.TestCase):
    def setUp(self):
        self.store = FeatureStore([warehouse_event("a", 0, 0, 0.25)])
        self.bundle = (*fitted_bundle("ridge"), {"version": "v2"})
        self.order = {"order_id": "o", "customer_id": "u", "warehouse_id": "wh-0",
                      "decision_at": 15, "distance_km": 100.0, "weather": "rain"}

    def test_input_ordering_uses_shared_offline_transform(self):
        service = PredictionService(self.bundle, self.store)
        expected = round(estimate(*self.bundle[:2], (100.0, 0.25, 1.0)), 6)
        code, normal = service.predict(self.order)
        self.assertEqual(code, 200)
        self.assertEqual(normal["eta_hours"], expected)
        self.assertEqual(service.predict(dict(reversed(list(self.order.items())))), (code, normal))
        self.assertEqual(self.bundle[1]["features"], list(FEATURES))

    def test_http_input_errors_and_dependency_timeout(self):
        def timeout(warehouse, at):
            raise TimeoutError

        service = PredictionService(self.bundle, self.store, lookup=timeout)
        with running_server(service) as port:
            for case, expected in (({**self.order, "weather": "snow"}, 422),
                                   ({k: v for k, v in self.order.items() if k != "distance_km"}, 422),
                                   (self.order, 200)):
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
                try:
                    connection.request("POST", "/predict", json.dumps(case),
                                       {"Content-Type": "application/json"})
                    response = connection.getresponse()
                    result = json.loads(response.read())
                    self.assertEqual(response.status, expected)
                    if expected == 200:
                        self.assertTrue(result["degraded"])
                        self.assertEqual(result["reason"], "feature_timeout")
                        self.assertEqual(result["eta_hours"], self.bundle[0]["fallback_hours"])
                finally:
                    connection.close()

    def test_corrupt_online_feature_is_503(self):
        service = PredictionService(self.bundle, self.store, lookup=lambda warehouse, at: 1.7)
        status, response = service.predict(self.order)
        self.assertEqual(status, 503)
        self.assertEqual(response["error"], "feature_contract_violation")


class ReleaseTests(unittest.TestCase):
    def test_latency_rule_and_sample_floor(self):
        rules = load_config()["release"]
        stable = {"n": 100, "errors": 0, "degraded": 0, "p95_ms": 40}
        slow = {**stable, "p95_ms": 120}
        state = Rollout("canary")
        self.assertEqual(decide(state, stable, {**slow, "n": 5}, rules, 100)[1], "insufficient_data")
        self.assertEqual(decide(state, stable, slow, rules, 100), (Rollout("stable"), "rollback_latency"))
        broken = {**stable, "errors": 2}
        state, action = decide(state, stable, broken, rules, 100)
        self.assertEqual(action, "first_bad_canary_window")
        self.assertEqual(decide(state, stable, broken, rules, 100), (Rollout("stable"), "rollback"))
        self.assertEqual(decide(state, stable, stable, rules, 100), (Rollout("canary"), "hold_canary"))

    def test_actual_replay_returns_versioned_compatible_bundle(self):
        config = load_config()
        config["orders_per_day"] = 48
        config["days"].update(test_end=2, replay_end=10)
        config["generator"]["shift_day"] = 8
        config["release"]["min_per_version"] = 1
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            tables, _ = generate(config, root)
            rows = prepare(tables, config)
            snapshot = root / "warehouse_events.jsonl"
            for version, kind in (("v1", "median"), ("v2", "ridge")):
                write_bundle(root / version, version, fitted_bundle(kind), snapshot, "test", {})
            stable, candidate = [load_bundle(root / version, snapshot) for version in ("v1", "v2")]
            store = FeatureStore(tables["warehouse_events"])
            events, served, shadow = replay(rows, store, stable, candidate, config)
            rollback = next(item for item in events if item["action"] == "rollback")
            self.assertEqual(rollback["restored_bundle"], stable[2])
            self.assertNotEqual(candidate[2]["transform_sha256"], stable[2]["transform_sha256"])
            recovery = [row for row in served if row["day"] > rollback["day"]]
            self.assertTrue(recovery and all(row["status"] == 200 and row["bundle"] == stable[2]
                                             for row in recovery))
            self.assertTrue(shadow and all(row["assigned_version"] == "v1" for row in shadow))
            users = {order["order_id"]: order["customer_id"] for order in tables["orders"]}
            for row in served:
                if row["day"] == 4:
                    flag = assigned_canary(users[row["order_id"]], config["release"]["canary_share"])
                    self.assertEqual(row["assigned_version"], "v2" if flag else "v1")
            write_jsonl(snapshot, [*tables["warehouse_events"], warehouse_event("bad", 10, 11, 0)])
            with self.assertRaises(ValueError):
                load_bundle(root / "v1", snapshot)


if __name__ == "__main__":
    unittest.main()
