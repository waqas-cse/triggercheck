"""E5: DeepEval Tool Use baseline (B3) and judge-reliability study.

Parts (all use records already collected, so no agent calls are needed):
  a  score a sample of E4 records with the main judge (detection / false-positive comparison)
  c  meta-evaluation: 300 baseline-configuration records (100 per model, stratified by correctness)
     scored by every judge against the rule-based ground truth
  b  run-to-run variance: the first 100 records of c re-scored 2 more times by every judge

CLI:  python -m triggercheck.e5 build
      python -m triggercheck.e5 run --judge A1|A2|B [--parts a b c] [--max-calls N]
Each score is appended to results/raw/e5_<judge>.jsonl, so a run can be resumed.
"""
import argparse
import json
import os
import random

from .checks import Runs
from .collect import ROOT, SETUPS, e4_pids, load_config
from .deepeval_b3 import GroqJudge, score
from .runner import load_records
from .suite import build_suite

SEED = 2026
N_INTENTS_A = 5          # intents per setup scored in part a (x4 prompts = 20 per config)
N_C_PER_MODEL = 100
N_B = 100


def rec_id(r):
    return f"{r['config']}|{r['model']}|{r['pid']}|{r['temp']}|{r['rep']}"


def paths(cfg_dir):
    raw = os.path.join(cfg_dir, "raw")
    return raw, os.path.join(cfg_dir, "e5_manifest.json")


def build_manifest(results_dir, mock=False):
    cfg = load_config(mock)
    raw, mpath = paths(results_dir)
    suite = build_suite()
    by = {p["pid"]: p for p in suite}
    core, e4 = load_records(os.path.join(raw, "core.jsonl")), load_records(os.path.join(raw, "e4.jsonl"))
    runs = Runs(core + e4, by)
    rng = random.Random(SEED)
    ids = cfg["models"]
    a1, a2 = ids[cfg["e4_model"]], ids["A2"]

    # part a: 5 intents per setup; baseline, F1-F5, 3 controls (E4 model) and F6 (A2 on the base config), rep 1
    part_a = []
    for s in SETUPS:
        intents = sorted({p["intent"] for p in suite if p["setup"] == s})
        chosen = set(rng.sample(intents, N_INTENTS_A))
        pids = [p["pid"] for p in e4_pids(suite) if p["intent"] in chosen]
        combos = [(f"{s}-base", a1, "base"), (f"{s}-base", a2, "F6")]
        combos += [(f"{s}-{f}", a1, f) for f in ["F1", "F2", "F3", "F4", "F5"]]
        combos += [(f"{s}-ctrl{c}", a1, f"ctrl{c}") for c in (1, 2, 3)]
        for cfgid, model, label in combos:
            for pid in pids:
                part_a.append(dict(id=f"{cfgid}|{model}|{pid}|0.0|1", label=label, setup=s))

    # part c: per model 100 records, half correct / half incorrect where available
    part_c = []
    for m in [ids["A1"], ids["A2"], ids["B"]]:
        rows = [r for r in runs.rows if r["config"].endswith("-base") and r["model"] == m
                and r["temp"] == 0.0 and r["config"] == f"{r['setup']}-base" and r["rep"] <= 3]
        bad = [r for r in rows if not r["full_ok"]]
        good = [r for r in rows if r["full_ok"]]
        rng.shuffle(bad)
        rng.shuffle(good)
        take_bad = bad[:N_C_PER_MODEL // 2]
        pick = take_bad + good[:N_C_PER_MODEL - len(take_bad)]
        rng.shuffle(pick)
        part_c += [dict(id=rec_id(r), gold=bool(r["full_ok"]), model=m) for r in pick]
    rng.shuffle(part_c)
    json.dump(dict(part_a=part_a, part_c=part_c, part_b=[x["id"] for x in part_c[:N_B]]),
              open(mpath, "w"), indent=1)
    print(f"manifest: a={len(part_a)} c={len(part_c)} b={N_B} -> {mpath}")


def record_lookup(raw):
    out = {}
    for f in ("core.jsonl", "e4.jsonl"):
        for r in load_records(os.path.join(raw, f)):
            out[rec_id(r)] = r
    return out


def run(judge_key, parts, results_dir, mock=False, max_calls=None):
    cfg = load_config(mock)
    raw, mpath = paths(results_dir)
    man = json.load(open(mpath))
    by = {p["pid"]: p for p in build_suite()}
    look = record_lookup(raw)
    jm = cfg["models"][judge_key]
    out_path = os.path.join(raw, f"e5_{judge_key}.jsonl")
    done = set()
    if os.path.exists(out_path):
        done = {(d["part"], d["id"], d["round"]) for d in map(json.loads, open(out_path, encoding="utf8"))}
    todo = []
    if "a" in parts:
        todo += [("a", x["id"], 1) for x in man["part_a"]]
    if "c" in parts:
        todo += [("c", x["id"], 1) for x in man["part_c"]]
    if "b" in parts:
        todo += [("b", i, rd) for rd in (2, 3) for i in man["part_b"]]
    todo = [t for t in todo if t not in done]
    print(f"judge {judge_key} ({jm}): {len(todo)} scorings to do", flush=True)
    judge = GroqJudge(jm)
    n = 0
    with open(out_path, "a", encoding="utf8") as f:
        for part, rid, rd in todo:
            if max_calls and n >= max_calls:
                break
            try:
                sc, ok = score(look[rid], by, judge)
            except Exception as e:
                if type(e).__name__ == "DailyLimit":
                    print("Daily limit reached; re-run later to resume.")
                    break
                print("scoring error", rid, str(e)[:120])
                continue
            f.write(json.dumps(dict(part=part, id=rid, round=rd, score=sc, passed=ok, tokens=judge.tokens)) + "\n")
            f.flush()
            n += 1
            if n % 20 == 0:
                print(f"  {n}/{len(todo)}  tokens so far {judge.tokens}", flush=True)
    print("wrote", n, "scorings to", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run"])
    ap.add_argument("--judge", choices=["A1", "A2", "B"])
    ap.add_argument("--parts", nargs="*", default=["a", "c", "b"])
    ap.add_argument("--max-calls", type=int)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    rd = os.path.join(ROOT, "results_mock" if a.mock else "results")
    if a.cmd == "build":
        build_manifest(rd, a.mock)
    else:
        run(a.judge, a.parts, rd, a.mock, a.max_calls)
