import argparse
import shutil
from pathlib import Path

from data.generate import generate
from src.benchmark import compare
from src.common import DAY, digest, load_config, origin_of, source_version, write_csv, write_json, write_jsonl
from src.features import FeatureStore
from src.monitor import delayed_quality
from src.replay import replay
from src.service import load_bundle, request_payload
from src.tables import render_tables
from src.train import prepare, train, write_bundle
from src.update import update_cycle


def run(config_path, output):
    config = load_config(config_path)
    code = source_version()
    artifacts, reports = output / "artifacts", output / "reports"
    print("Generating events and training the model ladder", flush=True)
    tables, checksums = generate(config, output / "data")
    rows = prepare(tables, config)
    fitted, offline, fit_rows, test = train(rows, config)
    write_json(reports / "data_manifest.json", {
        "seed": config["seed"], "code_sha256": code, "config_sha256": digest(config_path),
        "data": checksums,
    })
    write_json(reports / "offline.json", offline)
    artifacts.mkdir(parents=True, exist_ok=True)
    snapshot = artifacts / "warehouse_events.jsonl"
    shutil.copyfile(output / "data" / "warehouse_events.jsonl", snapshot)
    write_json(artifacts / "sample_request.json", request_payload(test[0]["order"]))
    data_checksums = {name: details["sha256"] for name, details in checksums.items()}
    for version, model in fitted.items():
        write_bundle(artifacts / version, version, model, snapshot, code, data_checksums)
    stable, candidate = [load_bundle(artifacts / version, snapshot) for version in ("v1", "v2")]

    print("Measuring HTTP scan and indexed lookup at fixed load", flush=True)
    performance, http_rows, local_rows = compare(candidate, tables["warehouse_events"], test, config["service"])
    performance["artifact_bytes"] = sum(path.stat().st_size for path in (artifacts / "v2").iterdir())
    performance["snapshot_bytes"] = snapshot.stat().st_size
    performance["offline_v2"] = offline["test"]["v2"]["all"]
    parity = performance["parity"]
    budget = config["service"]["p95_budget_ms"]
    scan, indexed = [performance[mode]["http"] for mode in ("scan", "indexed")]
    index_is_valid = all(parity[key] for key in ("lookup_equal", "responses_equal"))
    index_is_valid &= indexed["errors"] == 0 and indexed["degraded"] == 0 and indexed["p95_ms"] <= budget
    keep_index = index_is_valid and indexed["p95_ms"] <= scan["p95_ms"]
    performance["serving_lookup"] = "indexed" if keep_index else "scan"
    write_json(artifacts / "serving.json", {"lookup": performance["serving_lookup"]})
    write_json(reports / "performance.json", performance)
    write_csv(reports / "local_latencies.csv", local_rows)

    print("Replaying shadow, canary and rollback", flush=True)
    store = FeatureStore(tables["warehouse_events"], indexed=keep_index)
    events, observed, shadow = replay(rows, store, stable, candidate, config)
    write_jsonl(reports / "release.jsonl", events)
    write_jsonl(reports / "served.jsonl", observed)
    write_jsonl(reports / "shadow.jsonl", shadow)
    as_of = origin_of(config) + config["days"]["replay_end"] * DAY
    cohorts, monitor_report = delayed_quality(observed, tables["labels"], as_of, origin_of(config))
    monitor_report["drift_alerts"] = [event for event in events if event["rain_monitor"]["alert"]]
    monitor_report["rollback_events"] = [event for event in events if event["action"].startswith("rollback")]
    write_csv(reports / "cohorts.csv", cohorts)
    write_json(reports / "monitor.json", monitor_report)

    print("Training and checking a new version on mature replay labels", flush=True)
    update, update_rows = update_cycle(
        rows, fit_rows, offline["chosen"], stable, store, config, artifacts, snapshot, code, data_checksums,
    )
    write_json(reports / "update.json", update)
    write_csv(reports / "http_latencies.csv", [*http_rows, *update_rows])
    (reports / "tables.md").write_text(render_tables(offline, performance, events, update),
                                     encoding="utf-8", newline="\n")
    print(f"Finished. New candidate decision: {update['decision']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("run"))
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
