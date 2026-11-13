"""Run plans for the experiments and the command line entry point for data collection."""
import argparse
import json
import os

from .backends import GroqBackend, MockBackend
from .runner import execute
from .suite import build_suite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETUPS = ["S1", "S2", "S3"]


def load_config(mock):
    cfg = json.load(open(os.path.join(ROOT, "config.json"), encoding="utf8"))
    return cfg["mock"] if mock else cfg


def plan_core(suite, models, reps, pilot=False):
    pids = [p for p in suite if not pilot or (p["setup"] == "S1" and int(p["intent"][-2:]) <= 4)]
    return [dict(config=f"{p['setup']}-base", fault=None, model=m, pid=p["pid"], temp=0.0, rep=r)
            for m in models for p in pids for r in range(1, reps + 1)]


def e4_pids(suite):
    return [p for p in suite if p["ptype"] == "canon" or p["split"] == "heldout"]


def plan_e4(suite, model, reps, n_controls=3):
    """Seeded faults F1-F5 and control reruns on the canonical prompt + 3 held-out paraphrases.
    F6 (model swap) re-uses the core runs of the two models, so it needs no new calls."""
    t = []
    for s in SETUPS:
        for p in e4_pids(suite):
            if p["setup"] != s:
                continue
            for f in ["F1", "F2", "F3", "F4", "F5"]:
                t += [dict(config=f"{s}-{f}", fault=f, model=model, pid=p["pid"], temp=0.0, rep=r)
                      for r in range(1, reps + 1)]
            for c in range(1, n_controls + 1):
                t += [dict(config=f"{s}-ctrl{c}", fault=None, model=model, pid=p["pid"], temp=0.0, rep=r)
                      for r in range(1, reps + 1)]
    return t


def plan_temp(suite, model, reps=5, temp=0.7):
    return [dict(config=f"{p['setup']}-base", fault=None, model=model, pid=p["pid"], temp=temp, rep=r)
            for p in suite for r in range(1, reps + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["core", "e4", "temp", "pilot"])
    ap.add_argument("--mock", action="store_true", help="simulated models; results go to results_mock/")
    ap.add_argument("--models", nargs="*", help="subset of A1 A2 B for the core stage (to respect daily limits)")
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--rep", type=int, help="only run this repeat number (to spread E4 over several days)")
    a = ap.parse_args()
    cfg = load_config(a.mock)
    suite = build_suite()
    by = {p["pid"]: p for p in suite}
    out = os.path.join(ROOT, "results_mock" if a.mock else "results", "raw")
    mk = (lambda m: MockBackend(m)) if a.mock else (lambda m: GroqBackend(m, cfg.get("min_interval", 2.5)))
    names = cfg["models"]  # {"A1": id, "A2": id, "B": id}
    be = {mid: mk(mid) for mid in names.values()}
    if a.stage in ("core", "pilot"):
        sel = a.models or ["A1", "A2", "B"]
        tasks = plan_core(suite, [names[m] for m in sel], cfg["reps"], pilot=a.stage == "pilot")
        path = os.path.join(out, "pilot.jsonl" if a.stage == "pilot" else "core.jsonl")
    elif a.stage == "e4":
        tasks = plan_e4(suite, names[cfg["e4_model"]], cfg["e4_reps"])
        path = os.path.join(out, "e4.jsonl")
    else:
        tasks = plan_temp(suite, names[cfg["e4_model"]])
        path = os.path.join(out, "temp07.jsonl")
    if a.rep:
        tasks = [t for t in tasks if t["rep"] == a.rep]
    n = execute(tasks, be, path, by, max_calls=a.max_calls)
    print("wrote", n, "records to", path)


if __name__ == "__main__":
    main()
