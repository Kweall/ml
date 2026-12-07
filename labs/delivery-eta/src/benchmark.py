import http.client
import json
import platform
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from src.features import FeatureStore
from src.service import PredictionService, request_payload, running_server
from src.train import estimate


def percentiles(values):
    return {key: float(value) for key, value in zip(
        ("median_ms", "p95_ms"), np.quantile(values, [0.5, 0.95]),
    )} if values else {"median_ms": None, "p95_ms": None}


def store_profile(events, indexed):
    tracemalloc.start()
    try:
        store = FeatureStore(events, indexed)
        resident, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return store, {"allocated_bytes": resident, "peak_build_bytes": peak,
                   "cache_serialized_bytes": store.cache_bytes()}


def http_request(port, payload, scheduled):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    sent = time.perf_counter()
    try:
        connection.request("POST", "/predict", body=payload, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        body = response.read()
        finished = time.perf_counter()
        reply = json.loads(body)
        return {
            "status": response.status, "degraded": reply.get("degraded", False),
            "eta_hours": reply.get("eta_hours"), "interval90_hours": reply.get("interval90_hours"),
            "http_ms": (finished - sent) * 1000, "from_schedule_ms": (finished - scheduled) * 1000,
            "finished": finished,
        }
    except (OSError, ValueError, http.client.HTTPException):
        finished = time.perf_counter()
        return {"status": 0, "degraded": False, "eta_hours": None, "interval90_hours": None,
                "http_ms": (finished - sent) * 1000, "from_schedule_ms": (finished - scheduled) * 1000,
                "finished": finished}
    finally:
        connection.close()


def measure_http(service, orders, settings, mode):
    request_count = settings["requests_per_repeat"]
    payloads = [json.dumps(request_payload(row["order"])).encode("utf-8")
                for row in orders[:request_count]]
    if len(payloads) != request_count:
        raise ValueError("Not enough benchmark requests")
    records, runs = [], []
    with running_server(service) as port, ThreadPoolExecutor(max_workers=settings["client_workers"]) as pool:
        for repeat in range(1, settings["repeats"] + 1):
            for index in range(settings["warmup_requests"]):
                result = http_request(port, payloads[index % request_count], time.perf_counter())
                if result["status"] != 200:
                    raise RuntimeError(f"Service warmup failed for {mode}")
            started = time.perf_counter()
            pending = []
            for index, payload in enumerate(payloads):
                scheduled = started + index / settings["target_rps"]
                wait = scheduled - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                pending.append(pool.submit(http_request, port, payload, scheduled))
            batch = [future.result() for future in pending]
            duration = max(request_count / settings["target_rps"],
                           max(item["finished"] for item in batch) - started)
            for index, result in enumerate(batch):
                result.pop("finished")
                records.append({"mode": mode, "repeat": repeat, "index": index,
                                "order_id": orders[index]["order"]["order_id"], **result})
            runs.append({"repeat": repeat, "sent": request_count, "offered_rps": request_count / duration,
                         "good_rps": sum(row["status"] == 200 for row in batch) / duration,
                         **percentiles([row["http_ms"] for row in batch])})
    summary = {
        "n": len(records), "errors": sum(row["status"] != 200 for row in records),
        "degraded": sum(row["degraded"] for row in records),
        **percentiles([row["http_ms"] for row in records]),
        "scheduled_p95_ms": percentiles([row["from_schedule_ms"] for row in records])["p95_ms"],
        "runs": runs,
    }
    return summary, records


def measure_local(bundle, store, rows, mode):
    model, transform, _ = bundle
    inputs = [(row["order"]["warehouse_id"], row["order"]["decision_at"], row["x"]) for row in rows[:300]]
    lookup_times, model_times, raw = [], [], []
    for warehouse, at, x in inputs[:30]:
        store.lookup(warehouse, at)
        estimate(model, transform, x)
    for repeat in range(1, 4):
        for index, (warehouse, at, x) in enumerate(inputs):
            started = time.perf_counter_ns()
            store.lookup(warehouse, at)
            lookup_ms = (time.perf_counter_ns() - started) / 1e6
            started = time.perf_counter_ns()
            estimate(model, transform, x)
            model_ms = (time.perf_counter_ns() - started) / 1e6
            lookup_times.append(lookup_ms)
            model_times.append(model_ms)
            raw.append({"mode": mode, "repeat": repeat, "index": index,
                        "lookup_ms": lookup_ms, "model_ms": model_ms})
    return {"lookup": percentiles(lookup_times), "model_only": percentiles(model_times)}, raw


def compare(bundle, events, test, settings):
    report, http_rows, local_rows, outputs = {}, [], [], {}
    resolved = {}
    for mode in ("scan", "indexed"):
        store, memory = store_profile(events, mode == "indexed")
        resolved[mode] = [store.lookup(row["order"]["warehouse_id"], row["order"]["decision_at"])
                          for row in test]
        service = PredictionService(bundle, store)
        http, raw = measure_http(service, test, settings, mode)
        local, measurements = measure_local(bundle, store, test, mode)
        outputs[mode] = [(row["status"], row["eta_hours"], row["interval90_hours"]) for row in raw]
        report[mode] = {"memory": memory, "http": http, **local}
        http_rows.extend(raw)
        local_rows.extend(measurements)
    report["parity"] = {"test_rows": len(test), "lookup_equal": resolved["scan"] == resolved["indexed"],
                        "http_rows": len(outputs["scan"]), "responses_equal": outputs["scan"] == outputs["indexed"]}
    machine = {"os": platform.platform(), "python": platform.python_version(),
               "numpy": np.__version__, "processor": platform.processor(), "blas_threads": 1}
    return {"machine": machine, "settings": settings, **report}, http_rows, local_rows
