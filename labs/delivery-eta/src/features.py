from bisect import bisect_right
from collections import defaultdict
from numbers import Real
import math
import pickle


FEATURES = ("distance_km", "warehouse_load", "rain")
WEATHER = {"clear": 0.0, "rain": 1.0}


def finite_between(value, low, high):
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(value) and low <= value <= high)


class FeatureStore:
    def __init__(self, events, indexed=True):
        self.events = defaultdict(list)
        for event in events:
            key = (event["event_at"], event["arrived_at"], event["event_id"])
            self.events[event["warehouse_id"]].append((key, event["warehouse_load"]))
        self.index = {}
        self.indexed = indexed
        if indexed:
            for warehouse, history in self.events.items():
                visible = sorted((max(key[:2]), key, load) for key, load in history)
                times, values = [], []
                latest = None
                for at, key, load in visible:
                    if latest is not None and key <= latest:
                        continue
                    latest = key
                    if times and times[-1] == at:
                        values[-1] = load
                    else:
                        times.append(at)
                        values.append(load)
                self.index[warehouse] = times, values

    def lookup(self, warehouse_id, decision_at):
        if self.indexed:
            times, loads = self.index.get(warehouse_id, ((), ()))
            index = bisect_right(times, decision_at) - 1
            return loads[index] if index >= 0 else None
        eligible = ((key, load) for key, load in self.events.get(warehouse_id, ())
                    if key[0] <= decision_at and key[1] <= decision_at)
        latest = max(eligible, default=None)
        return None if latest is None else latest[1]

    def cache_bytes(self):
        return len(pickle.dumps(self.index, protocol=5)) if self.indexed else 0


def feature_values(order, warehouse_load):
    return float(order["distance_km"]), float(warehouse_load), WEATHER[order["weather"]]
