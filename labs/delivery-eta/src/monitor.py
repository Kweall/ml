from collections import defaultdict

import numpy as np

from src.common import DAY, utc_text
from src.train import cohort_mature, metrics


def delayed_quality(records, labels, as_of, origin):
    by_id = {label["order_id"]: label for label in labels}
    groups = defaultdict(list)
    for row in records:
        groups[row["day"], row["served_version"]].append(row)
    cohorts, overall = [], []
    for (day, version), rows in sorted(groups.items()):
        ready_labels = [row for row in rows if by_id[row["order_id"]]["arrived_at"] <= as_of]
        mature = cohort_mature(day, as_of, origin)
        status = "immature" if not mature else ("ready" if len(ready_labels) == len(rows) else "incomplete")
        scored = [(by_id[row["order_id"]]["delivery_hours"], row["eta_hours"], row["interval90_hours"])
                  for row in ready_labels if status == "ready" and row["status"] == 200]
        overall.extend(scored)
        outcome = score_records(scored)
        cohorts.append({
            "cohort_start_utc": utc_text(origin + day * DAY), "served_version": version,
            "n_orders": len(rows), "known_labels": len(ready_labels),
            "label_coverage": len(ready_labels) / len(rows), "status": status,
            "in_denominator": len(scored), **{key: outcome.get(key) if outcome else None for key in
                                              ("mae_hours", "underestimate_hours", "coverage", "mean_width_hours")},
        })
    return cohorts, {"as_of": utc_text(as_of), "n_scored": len(overall), "metrics": score_records(overall)}


def score_records(records):
    if not records:
        return None
    y, predictions, intervals = zip(*records)
    return metrics(np.asarray(y), np.asarray(predictions), intervals)
