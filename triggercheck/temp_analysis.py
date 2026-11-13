"""Supplementary condition: sampling temperature 0.7 versus 0 for the E4 model on the baseline configurations.

Reads results/raw/core.jsonl (temperature 0) and temp07.jsonl; writes results/tables/temperature.csv.
Run: python -m triggercheck.temp_analysis
"""
import os

import pandas as pd

from .analysis import Study
from .checks import Runs
from .runner import load_records


def metrics(runs, model, temp, st):
    rows = [r for r in runs.rows if r["model"] == model and r["temp"] == temp and r["config"] == f"{r['setup']}-base"]
    canon = [r for r in rows if r["ptype"] == "canon"]
    para = [r for r in rows if r["ptype"] != "canon"]
    fa = lambda xs: sum(x["tool_ok"] for x in xs) / len(xs)
    # repetition-only (B2): intents whose canonical prompt gave different calls across repeats
    flagged = 0
    for it in st.intents:
        a = runs.get(model, f"{it[:2]}-base", f"{it}-canon", temp)
        if len(a) > 1 and any(not runs.same(a[0], x) for x in a[1:]):
            flagged += 1
    t, fails, n = tfr_all(runs, model, st, temp)
    reps = max(r["rep"] for r in rows)
    return dict(temperature=temp, repeats=reps, canonical_accuracy=fa(canon), paraphrase_accuracy=fa(para),
                repetition_only_flags=f"{flagged}/{len(st.intents)}", framework_tfr=t, framework_cases=n)


def tfr_all(runs, model, st, temp):
    fails = n = 0
    for s in ("S1", "S2", "S3"):
        pids = [p["pid"] for p in st.suite if p["setup"] == s]
        for pid in pids:
            p = st.by[pid]
            if p["ptype"] == "canon":
                continue
            a, b = runs.get(model, f"{s}-base", pid, temp), runs.get(model, f"{s}-base", p["intent"] + "-canon", temp)
            if not a or not b:
                continue
            n += 1
            flags = [not runs.same(x, y) for x, y in zip(a, b)]
            fails += sum(flags) >= min(2, len(flags))
    return (fails / n if n else float("nan")), fails, n


def main():
    st = Study()
    raw = os.path.join(st.dir, "raw")
    p = os.path.join(raw, "temp07.jsonl")
    if not os.path.exists(p):
        print("no temp07.jsonl yet")
        return
    model = st.ids[st.cfg["e4_model"]]
    runs = Runs(st.core + load_records(p), st.by)
    rows = [metrics(runs, model, 0.0, st), metrics(runs, model, 0.7, st)]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(st.tab, "temperature.csv"), index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
