import argparse
import json
import math
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from src.common import digest, read_jsonl
from src.features import FEATURES, WEATHER, FeatureStore, feature_values, finite_between
from src.train import MODEL_KINDS, estimate, interval


def load_bundle(path, snapshot):
    manifest, model, transform = [
        json.loads((path / name).read_text(encoding="utf-8"))
        for name in ("manifest.json", "model.json", "transform.json")
    ]
    if (manifest["version"] != path.name or manifest["features"] != list(FEATURES)
            or transform["features"] != list(FEATURES)
            or manifest["data"]["warehouse_sha256"] != digest(snapshot)
            or manifest["model_sha256"] != digest(path / "model.json")
            or manifest["transform_sha256"] != digest(path / "transform.json")):
        raise ValueError(f"Incompatible bundle {path}")
    dimension = dict(zip(MODEL_KINDS, (0, 3, 8)))[model["kind"]]
    vectors = (model["weights"], transform["mean"], transform["scale"])
    constants = [model[key] for key in ("intercept", "radius", "fallback_radius", "fallback_hours")]
    if (any(len(vector) != dimension for vector in vectors)
            or not all(math.isfinite(value) for vector in (*vectors, constants) for value in vector)
            or any(value <= 0 for value in transform["scale"])
            or min(model["radius"], model["fallback_radius"]) < 0):
        raise ValueError(f"Invalid parameter shapes or values in {path}")
    identity = {"version": manifest["version"], "data_sha256": manifest["data"]["warehouse_sha256"],
                "model_sha256": manifest["model_sha256"], "transform_sha256": manifest["transform_sha256"]}
    return model, transform, identity


def request_payload(order):
    names = ("order_id", "customer_id", "warehouse_id", "decision_at", "distance_km", "weather")
    return {name: order[name] for name in names}


class PredictionService:
    def __init__(self, bundle, store, lookup=None):
        self.model, self.transform, self.identity = bundle
        self.lookup = store.lookup if lookup is None else lookup
        self.warehouses = set(store.events)

    def predict(self, order):
        if not isinstance(order, dict):
            return 422, {"error": "invalid_request"}
        valid = all(isinstance(order.get(key), str) and order[key] for key in ("order_id", "customer_id"))
        warehouse, weather, decision_at = (order.get(key) for key in ("warehouse_id", "weather", "decision_at"))
        if (not valid or not isinstance(warehouse, str) or warehouse not in self.warehouses
                or not isinstance(weather, str) or weather not in WEATHER
                or type(decision_at) is not int or decision_at < 0
                or not finite_between(order.get("distance_km"), 0, 1000)):
            return 422, {"error": "invalid_request"}

        base = {"order_id": order["order_id"], "request_id": "eta-" + order["order_id"],
                "bundle": self.identity}
        reason = None
        try:
            load = self.lookup(warehouse, decision_at)
        except TimeoutError:
            reason, load = "feature_timeout", None
        except ConnectionError:
            reason, load = "feature_unavailable", None
        if load is None:
            reason = reason or "feature_missing"
        elif not finite_between(load, 0, 1):
            return 503, {**base, "error": "feature_contract_violation"}
        values = None if reason else feature_values(order, load)
        predicted = estimate(self.model, self.transform, values)
        lower, upper = interval(self.model, predicted, fallback=bool(reason))
        return 200, {**base, "eta_hours": round(predicted, 6),
                     "interval90_hours": [round(lower, 6), round(upper, 6)],
                     "degraded": bool(reason), "reason": reason}


def make_server(service, host="127.0.0.1", port=0):
    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload):
            body = json.dumps(payload, allow_nan=False, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self.reply(200, {"ready": True, "bundle": service.identity})
            else:
                self.reply(404, {"error": "not_found"})

        def do_POST(self):
            if self.path != "/predict":
                self.reply(404, {"error": "not_found"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 8192:
                    raise ValueError("invalid length")
                order = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeError):
                self.reply(422, {"error": "invalid_json"})
                return
            self.reply(*service.predict(order))

    return ThreadingHTTPServer((host, port), Handler)


@contextmanager
def running_server(service):
    with make_server(service) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--version", default="v2")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--lookup", choices=("auto", "scan", "indexed"), default="auto")
    args = parser.parse_args()
    snapshot = args.artifacts / "warehouse_events.jsonl"
    bundle = load_bundle(args.artifacts / args.version, snapshot)
    lookup = args.lookup
    if lookup == "auto":
        settings = json.loads((args.artifacts / "serving.json").read_text(encoding="utf-8"))
        lookup = settings["lookup"]
    store = FeatureStore(read_jsonl(snapshot), indexed=lookup == "indexed")
    with make_server(PredictionService(bundle, store), port=args.port) as server:
        print(f"Serving {args.version} on http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
