"""Resumable run collection. Every run is one JSON line in a records file keyed by
(config, model, prompt, temperature, rep); finished keys are skipped on restart."""
import json
import os
import time
from datetime import datetime, timezone

from .backends import DailyLimit
from .faults import make_config
from .suite import tool_schemas


def key(r):
    return (r["config"], r["model"], r["pid"], r["temp"], r["rep"])


def load_records(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path, encoding="utf8") if l.strip()]


def execute(tasks, backends, path, suite_by_pid, max_calls=None, log_every=25):
    """tasks: list of dict(config=<id>, fault=<F1..F5|None>, model, pid, temp, rep, tag).
    backends: {model: backend}. Returns number of new records written."""
    done = {key(r) for r in load_records(path)}
    todo = [t for t in tasks if key(t) not in done]
    print(f"{len(tasks)} tasks, {len(tasks) - len(todo)} already done, {len(todo)} to run", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    n = 0
    cfg_cache = {}
    with open(path, "a", encoding="utf8") as f:
        for t in todo:
            if max_calls and n >= max_calls:
                break
            p = suite_by_pid[t["pid"]]
            ck = (p["setup"], t.get("fault"))
            cfg_cache.setdefault(ck, make_config(*ck))
            cfg = cfg_cache[ck]
            be = backends[t["model"]]
            t0 = time.time()
            try:
                res = be.call(cfg["system"], p["text"], tool_schemas(cfg["tools"]), t["temp"])
            except DailyLimit as e:
                print("Daily/token limit reached for", t["model"], "-", e, "\nRe-run later to resume.")
                break
            rec = dict(t, **res, latency=round(time.time() - t0, 2),
                       ts=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            if n % log_every == 0:
                print(f"  {n}/{len(todo)} done", flush=True)
    return n
