import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
MATURITY = 7 * DAY + 3600


def load_config(path=ROOT / "config.json"):
    return json.loads(path.read_text(encoding="utf-8"))


def utc_text(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).isoformat()


def origin_of(config):
    return int(datetime.fromisoformat(config["origin_utc"]).timestamp())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                    encoding="utf-8", newline="\n")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def source_version():
    files = [ROOT / "config.json", ROOT / "requirements.txt"]
    files.extend(ROOT.glob("src/*.py"))
    files.extend(ROOT.glob("data/*.py"))
    files.extend(ROOT.glob("tests/*.py"))
    manifest = "\n".join(f"{path.relative_to(ROOT).as_posix()} {digest(path)}"
                         for path in sorted(files))
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()
