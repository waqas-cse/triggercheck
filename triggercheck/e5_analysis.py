"""E5 analysis: DeepEval Tool Use (B3) against the framework, and judge reliability.

Reads results/raw/e5_<judge>.jsonl and results/e5_manifest.json; writes results/tables/e5_*.csv and
results/summary.json['E5']. Run: python -m triggercheck.e5_analysis
"""
import json
import os

import numpy as np
import pandas as pd

from .analysis import Study, _ci
from .checks import cohen_kappa, release, wilson
from .e5 import rec_id, record_lookup
from .collect import SETUPS

JUDGES = ["B", "A2"]          # B (gpt-oss-20b) is the main judge; A2 (Qwen) is the second judge
MAIN = "B"


def load_scores(raw, judge):
    p = os.path.join(raw, f"e5_{judge}.jsonl")
    out = {}
    if os.path.exists(p):
        for d in map(json.loads, open(p, encoding="utf8")):
            out[(d["part"], d["id"], d["round"])] = d
    return out


def kappa(a, b):
    return float(cohen_kappa([bool(x) for x in a], [bool(y) for y in b]))


def prf(pred, gold):
    pred, gold = np.array(pred, bool), np.array(gold, bool)
    tp, fp, fn = (pred & gold).sum(), (pred & ~gold).sum(), (~pred & gold).sum()
    return dict(accuracy=float((pred == gold).mean()),
                precision=float(tp / (tp + fp)) if tp + fp else float("nan"),
                recall=float(tp / (tp + fn)) if tp + fn else float("nan"),
                kappa=kappa(pred, gold),
                pass_rate=float(pred.mean()))


def main():
    st = Study()
    raw = os.path.join(st.dir, "raw")
    man = json.load(open(os.path.join(st.dir, "e5_manifest.json")))
    look = record_lookup(raw)
    sc = {j: load_scores(raw, j) for j in JUDGES}
    out = {}

    # ------------------------------------------------------------------ E5c judge accuracy vs rule-based ground truth
    gold = {x["id"]: x["gold"] for x in man["part_c"]}
    model_of = {x["id"]: x["model"] for x in man["part_c"]}
    rows = []
    for j in JUDGES:
        for t in (0.3, 0.5, 0.7):
            ids = [i for i in gold if ("c", i, 1) in sc[j]]
            pred = [sc[j][("c", i, 1)]["score"] >= t for i in ids]
            rows.append(dict(judge=st.cfg["models"][j], threshold=t, n=len(ids), **prf(pred, [gold[i] for i in ids])))
    for j in JUDGES:
        for m in sorted(set(model_of.values())):
            ids = [i for i in gold if model_of[i] == m and ("c", i, 1) in sc[j]]
            pred = [sc[j][("c", i, 1)]["passed"] for i in ids]
            rows.append(dict(judge=st.cfg["models"][j], threshold="0.5 / " + m.split("/")[-1], n=len(ids),
                             **prf(pred, [gold[i] for i in ids])))
    c_df = pd.DataFrame(rows)
    c_df.to_csv(os.path.join(st.tab, "e5_judge_accuracy.csv"), index=False)
    ids = [i for i in gold if all(("c", i, 1) in sc[j] for j in JUDGES)]
    out["kappa_between_judges"] = kappa([sc["B"][("c", i, 1)]["passed"] for i in ids],
                                        [sc["A2"][("c", i, 1)]["passed"] for i in ids])
    out["judge_accuracy"] = {r["judge"]: r["accuracy"] for r in rows if r["threshold"] == 0.5}

    # ------------------------------------------------------------------ E5b run-to-run variance
    rows = []
    for j in JUDGES:
        flip, rng, n = 0, [], 0
        for i in man["part_b"]:
            s = [sc[j].get(("c", i, 1)), sc[j].get(("b", i, 2)), sc[j].get(("b", i, 3))]
            if any(x is None for x in s):
                continue
            n += 1
            v = [x["score"] for x in s]
            rng.append(max(v) - min(v))
            flip += len({x["passed"] for x in s}) > 1
        lo, hi = wilson(flip, n)
        rows.append(dict(judge=st.cfg["models"][j], records=n, verdict_flips=flip, flip_rate=flip / n if n else float("nan"),
                         ci_low=lo, ci_high=hi, mean_score_range=float(np.mean(rng)) if rng else float("nan"),
                         share_score_varies=float(np.mean([r > 0 for r in rng])) if rng else float("nan")))
    pd.DataFrame(rows).to_csv(os.path.join(st.tab, "e5_judge_variance.csv"), index=False)

    # ------------------------------------------------------------------ E5a detection / false positives
    j = MAIN
    a_ids = [x for x in man["part_a"] if ("a", x["id"], 1) in sc[j]]
    detail = []
    pids_by_setup = {}
    for x in man["part_a"]:
        pids_by_setup.setdefault(x["setup"], set()).add(x["id"].split("|")[2])
    complete = len(a_ids) == len(man["part_a"])
    out["part_a_scored"] = len(a_ids)
    mod = st.ids[st.cfg["e4_model"]]
    a2 = st.ids["A2"]
    items = []
    for s in SETUPS:
        pids = sorted(pids_by_setup[s])
        base = f"{s}-base"
        for f in ["F1", "F2", "F3", "F4", "F5", "F6"]:
            cand, cm = (f"{s}-{f}", mod) if f != "F6" else (base, a2)
            items.append(dict(setup=s, kind="fault", fault=f, cand=cand, cmodel=cm, base=base, bmodel=mod, pids=pids))
        for c in (1, 2, 3):
            items.append(dict(setup=s, kind="control", fault="ctrl", cand=f"{s}-ctrl{c}", cmodel=mod, base=base,
                              bmodel=mod, pids=pids))
    # DeepEval pass rate per (setup, label) on the 20-prompt sample
    lab = {}
    for x in man["part_a"]:
        lab.setdefault((x["setup"], x["label"]), []).append(x["id"])

    def pass_rate(setup, label):
        v = [sc[j][("a", i, 1)]["passed"] for i in lab[(setup, label)] if ("a", i, 1) in sc[j]]
        return float(np.mean(v)) if v else float("nan")

    for it in items:
        label = it["fault"] if it["kind"] == "fault" else it["cand"].split("-")[1]
        it["label"] = label
        it["de_base"] = pass_rate(it["setup"], "base")
        it["de_cand"] = pass_rate(it["setup"], label)
        it["de_drop"] = it["de_base"] - it["de_cand"]
        r = release(st.runs_e4, it["cmodel"], it["cand"], it["base"], it["pids"], 1e9, it["bmodel"], 2)
        it.update(fw_diff=r["diff"], fw_broke=r["broke_valid"])
    ctrl = [it for it in items if it["kind"] == "control"]
    for it in items:
        o = [c for c in ctrl if c["setup"] != it["setup"]]
        it["fw_tau"] = max(0.0, float(np.percentile([c["fw_diff"] for c in o], 95)))
        it["de_tau"] = max(0.0, float(np.nanpercentile([c["de_drop"] for c in o], 95)))
        it["fw_blocked"] = bool(it["fw_diff"] > it["fw_tau"] or it["fw_broke"])
        it["de_blocked"] = bool(it["de_drop"] > it["de_tau"])
    df = pd.DataFrame([{k: v for k, v in it.items() if k != "pids"} for it in items])
    df.to_csv(os.path.join(st.tab, "e5_detail.csv"), index=False)
    rows = []
    for name, col in [("TriggerCheck (same 20-prompt sample)", "fw_blocked"), (f"DeepEval Tool Use ({st.cfg['models'][j]})", "de_blocked")]:
        f_, c_ = df[df.kind == "fault"][col], df[df.kind == "control"][col]
        rows.append(dict(method=name, detected=int(f_.sum()), faults=len(f_), detection=f_.mean(),
                         det_ci_low=_ci(int(f_.sum()), len(f_))[0], det_ci_high=_ci(int(f_.sum()), len(f_))[1],
                         false_alarms=int(c_.sum()), controls=len(c_), fp=c_.mean(),
                         fp_ci_low=_ci(int(c_.sum()), len(c_))[0], fp_ci_high=_ci(int(c_.sum()), len(c_))[1]))
    # fixed-threshold variant: DeepEval blocks when pass rate falls by more than 10 points
    for d0 in (0.10,):
        blk = df.de_drop > d0
        f_, c_ = blk[df.kind == "fault"], blk[df.kind == "control"]
        rows.append(dict(method=f"DeepEval, fixed rule: pass rate down > {d0:.0%}", detected=int(f_.sum()), faults=len(f_),
                         detection=f_.mean(), det_ci_low=_ci(int(f_.sum()), len(f_))[0], det_ci_high=_ci(int(f_.sum()), len(f_))[1],
                         false_alarms=int(c_.sum()), controls=len(c_), fp=c_.mean(),
                         fp_ci_low=_ci(int(c_.sum()), len(c_))[0], fp_ci_high=_ci(int(c_.sum()), len(c_))[1]))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(st.tab, "e5_summary.csv"), index=False)
    bf = df[df.kind == "fault"].groupby("fault")[["fw_blocked", "de_blocked"]].sum().reset_index()
    bf.to_csv(os.path.join(st.tab, "e5_by_fault.csv"), index=False)

    # record-level: does DeepEval agree with rule-based correctness on the part-a sample?
    g, p = [], []
    for x in a_ids:
        r = look[x["id"]]
        g.append(bool(_full_ok(st, r)))
        p.append(sc[j][("a", x["id"], 1)]["passed"])
    out["part_a_record_agreement"] = prf(p, g) if g else {}
    pd.DataFrame([out["part_a_record_agreement"]]).to_csv(os.path.join(st.tab, "e5_record_agreement.csv"), index=False)

    # ------------------------------------------------------------------ disagreement sheet for manual labelling
    by = st.by
    sheet = []
    for x in man["part_c"]:
        i = x["id"]
        s = {jj: sc[jj].get(("c", i, 1)) for jj in JUDGES}
        if any(v is None for v in s.values()):
            continue
        vs = [bool(s[jj]["passed"]) for jj in JUDGES]
        if len(set(vs)) > 1 or any(v != x["gold"] for v in vs):
            r = look[i]
            sheet.append(dict(id=i, request=by[r["pid"]]["text"], tool=r.get("tool"), args=json.dumps(r.get("args")),
                              rule_based_correct=x["gold"], judge_gptoss20b=vs[0], score_gptoss20b=s["B"]["score"],
                              judge_qwen=vs[1], score_qwen=s["A2"]["score"], author1_label="", author2_label=""))
    for x, gg, pp in zip(a_ids, g, p):
        if gg != pp:
            r = look[x["id"]]
            sheet.append(dict(id=x["id"], request=by[r["pid"]]["text"], tool=r.get("tool"), args=json.dumps(r.get("args")),
                              rule_based_correct=gg, judge_gptoss20b=pp, score_gptoss20b=sc[j][("a", x["id"], 1)]["score"],
                              judge_qwen=sc["A2"].get(("a", x["id"], 1), {}).get("passed", ""),
                              score_qwen=sc["A2"].get(("a", x["id"], 1), {}).get("score", ""), author1_label="", author2_label=""))
    pd.DataFrame(sheet).to_csv(os.path.join(st.tab, "e5_disagreements.csv"), index=False)
    out["disagreement_records"] = len(sheet)
    out["complete"] = complete
    sm = os.path.join(st.dir, "summary.json")
    d = json.load(open(sm))
    d["E5"] = out
    json.dump(d, open(sm, "w"), indent=1, default=float)
    print(summ.to_string())
    print(bf.to_string())
    print(c_df.to_string())
    print(pd.read_csv(os.path.join(st.tab, "e5_judge_variance.csv")).to_string())
    print(json.dumps(out, indent=1, default=float))


def _full_ok(st, r):
    """Rule-based correctness of one record (same logic the framework uses)."""
    for x in st.runs_e4.get(r["model"], r["config"], r["pid"]):
        if x["rep"] == r["rep"]:
            return x["full_ok"]
    return False


if __name__ == "__main__":
    main()
