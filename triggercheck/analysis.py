"""Experiments E1-E4 and hypothesis tests H1-H3 on collected records. Writes CSV tables."""
import itertools
import json
import math
import os

import numpy as np
import pandas as pd
from scipy import stats

from .checks import (Runs, case_checks, case_failed, cohen_kappa, release, stability, tfr, wilson)
from .collect import ROOT, SETUPS, e4_pids, load_config
from .normalize import raw_value
from .runner import load_records
from .suite import build_suite

PT = ["lex", "syn", "ind"]


def _ci(x, n):
    lo, hi = wilson(x, n)
    return round(lo, 4), round(hi, 4)


class Study:
    def __init__(self, mock=False, results_dir=None):
        self.cfg = load_config(mock)
        self.dir = results_dir or os.path.join(ROOT, "results_mock" if mock else "results")
        self.tab = os.path.join(self.dir, "tables")
        os.makedirs(self.tab, exist_ok=True)
        self.suite = build_suite()
        self.by = {p["pid"]: p for p in self.suite}
        raw = os.path.join(self.dir, "raw")
        self.core = load_records(os.path.join(raw, "core.jsonl"))
        self.e4rec = load_records(os.path.join(raw, "e4.jsonl"))
        self.ids = self.cfg["models"]                      # {"A1": id, ...}
        self.models = [self.ids[k] for k in ("A1", "A2", "B")]
        self.label = {v: k for k, v in self.ids.items()}
        self.runs = Runs(self.core + self.e4rec, self.by)
        # E4 may have fewer repeats than the core run (quota); compare like with like
        self.e4_reps = max([r["rep"] for r in self.e4rec] or [1])
        self.runs_e4 = Runs(self.core + self.e4rec, self.by, max_reps=self.e4_reps)
        self.intents = sorted({p["intent"] for p in self.suite})
        self.summary = {}

    def save(self, name, df):
        df.to_csv(os.path.join(self.tab, name + ".csv"), index=False)
        return df

    # ---------------------------------------------------------------- core metrics (E3)
    def core_metrics(self):
        rows = []
        for m in self.models:
            for s in SETUPS + ["ALL"]:
                pids = [p["pid"] for p in self.suite if s in (p["setup"], "ALL")]
                R = [x for pid in pids for x in self.runs.get(m, f"{self.by[pid]['setup']}-base", pid)]
                can = [x for x in R if x["ptype"] == "canon"]
                par = [x for x in R if x["ptype"] != "canon"]
                scr_n = scr_x = 0
                for p in self.suite:
                    if p["ptype"] == "canon" or s not in (p["setup"], "ALL"):
                        continue
                    a = self.runs.get(m, f"{p['setup']}-base", p["pid"])
                    b = self.runs.get(m, f"{p['setup']}-base", p["intent"] + "-canon")
                    for x, y in zip(a, b):
                        scr_n += 1
                        scr_x += self.runs.same(x, y)
                sir = sum(x["valid"] for x in R)
                cases = [(p["pid"], p["setup"]) for p in self.suite if s in (p["setup"], "ALL")]
                nf = nc = 0
                for pid, st in cases:
                    v = case_checks(self.runs, m, f"{st}-base", pid)
                    if all(v[c] is None for c in ("C1", "C3")):
                        continue
                    nc += 1
                    nf += case_failed(v, ("C1", "C3"))
                tsa_c, tsa_p = sum(x["tool_ok"] for x in can), sum(x["tool_ok"] for x in par)
                rows.append(dict(model=self.label[m], setup=s,
                                 TSA_canon=tsa_c / len(can), TSA_canon_ci=_ci(tsa_c, len(can)),
                                 TSA_para=tsa_p / len(par), TSA_para_ci=_ci(tsa_p, len(par)),
                                 SCR=scr_x / scr_n, SCR_ci=_ci(scr_x, scr_n),
                                 SIR=sir / len(R), TFR_within=nf / nc, TFR_ci=_ci(nf, nc), cases=nc))
        return self.save("core_metrics", pd.DataFrame(rows))

    def scr_by_type(self):
        rows = []
        for m in self.models:
            for fam in PT:
                n = x_ = 0
                for p in self.suite:
                    if p["family"] != fam:
                        continue
                    a = self.runs.get(m, f"{p['setup']}-base", p["pid"])
                    b = self.runs.get(m, f"{p['setup']}-base", p["intent"] + "-canon")
                    for x, y in zip(a, b):
                        n += 1
                        x_ += self.runs.same(x, y)
                rows.append(dict(model=self.label[m], paraphrase_type=fam, SCR=x_ / n, ci=_ci(x_, n), n=n))
        return self.save("scr_by_paraphrase_type", pd.DataFrame(rows))

    def cross_model(self):
        rows = []
        for a, b in itertools.combinations(self.models, 2):
            la, lb = [], []
            pm = 0
            for p in self.suite:
                ra = self.runs.get(a, f"{p['setup']}-base", p["pid"])
                rb = self.runs.get(b, f"{p['setup']}-base", p["pid"])
                for x, y in zip(ra, rb):
                    la.append(x["tool"] or "none")
                    lb.append(y["tool"] or "none")
            cma = sum(x == y for x, y in zip(la, lb)) / len(la)
            rows.append(dict(model_a=self.label[a], model_b=self.label[b], CMA=cma,
                             CMA_ci=_ci(sum(x == y for x, y in zip(la, lb)), len(la)),
                             kappa=cohen_kappa(la, lb), n=len(la)))
        return self.save("cross_model_agreement", pd.DataFrame(rows))

    def run_stability(self):
        rows = []
        for m in self.models:
            n = s = 0
            for p in self.suite:
                a = self.runs.get(m, f"{p['setup']}-base", p["pid"])
                n += 1
                s += len({x["tool"] for x in a}) == 1
            rows.append(dict(model=self.label[m], same_tool_all_runs=s / n, ci=_ci(s, n)))
        return self.save("run_stability", pd.DataFrame(rows))

    def stability_scores(self):
        rows = [dict(model=self.label[m], intent=i, setup=i[:2],
                     stability=stability(self.runs, m, i[:2] + "-base", i))
                for m in self.models for i in self.intents]
        return self.save("stability_scores", pd.DataFrame(rows))

    # ---------------------------------------------------------------- E1 baselines, H1, H2
    def _intent_framework_fail(self, m, intent, k=2):
        """Intent fails the framework if any of its cases fails C1/C3 or C2 against another model."""
        s = intent[:2]
        cfg = f"{s}-base"
        out = dict(C1=False, C2=False, C3=False)
        for t in ["canon", "lex1", "lex2", "syn1", "syn2", "ind1", "ind2"]:
            pid = f"{intent}-{t}"
            for o in self.models:
                v = case_checks(self.runs, m, cfg, pid, None if o == m else (o, cfg), k)
                for c in out:
                    if v[c] is not None and v[c][0]:
                        out[c] = True
        return out

    def baselines(self):
        rows = []
        for m in self.models:
            for i in self.intents:
                s = i[:2]
                can = self.runs.get(m, f"{s}-base", f"{i}-canon")
                b1 = bool(can[0]["full_ok"])
                b2 = all(x["full_ok"] for x in can) and len({x["tool"] for x in can}) == 1
                f = self._intent_framework_fail(m, i)
                rows.append(dict(model=self.label[m], intent=i, setup=s, B1_pass=b1, B2_pass=b2,
                                 FW_fail=any(f.values()), **{f"fail_{c}": v for c, v in f.items()}))
        df = self.save("e1_intent_level", pd.DataFrame(rows))
        det = []
        for m, g in df.groupby("model"):
            fw = g[g.FW_fail]
            det.append(dict(model=m, intents=len(g), B1_flags=int((~g.B1_pass).sum()),
                            B2_flags=int((~g.B2_pass).sum()), framework_flags=int(len(fw)),
                            detection_gain=int((fw.B1_pass & fw.B2_pass).sum())))
        pooled = df[df.B1_pass & df.B2_pass]
        self.summary["H2"] = dict(n=len(pooled), x=int(pooled.FW_fail.sum()))
        w = pooled.fail_C1 | pooled.fail_C3   # within-model failures only (no cross-model C2)
        self.summary["H2_within"] = dict(n=len(pooled), x=int(w.sum()))
        self.summary["H2_by_model"] = {m: dict(n=int(len(g)), x=int((g.fail_C1 | g.fail_C3).sum()))
                                       for m, g in pooled.groupby("model")}
        return self.save("e1_detection", pd.DataFrame(det)), df

    def hypotheses(self, e1):
        res = []
        # H1: paired by intent and paraphrase, per model, exact McNemar
        h1p = []
        for m in self.models:
            b = c = 0
            for p in self.suite:
                if p["ptype"] == "canon":
                    continue
                a = self.runs.get(m, f"{p['setup']}-base", p["pid"])
                k_ = self.runs.get(m, f"{p['setup']}-base", p["intent"] + "-canon")
                pa = sum(x["tool_ok"] for x in a) >= 2
                ca = sum(x["tool_ok"] for x in k_) >= 2
                b += ca and not pa
                c += pa and not ca
            pv = stats.binomtest(int(b), int(b + c), 0.5).pvalue if b + c else 1.0
            h1p.append(pv)
            res.append(dict(hyp="H1", scope=self.label[m], stat=f"canon-ok/para-fail={b}, canon-fail/para-ok={c}",
                            p_raw=pv))
        # H2: share of B1&B2-passing intents that fail a framework check vs 10%
        h2 = self.summary["H2"]
        lo, hi = wilson(h2["x"], h2["n"])
        p2 = stats.binomtest(h2["x"], h2["n"], 0.10, alternative="greater").pvalue if h2["n"] else 1.0
        res.append(dict(hyp="H2", scope="pooled", stat=f"{h2['x']}/{h2['n']} = {h2['x']/max(h2['n'],1):.3f} "
                        f"[{lo:.3f}, {hi:.3f}] vs 10%", p_raw=p2))
        hw = self.summary["H2_within"]
        lo, hi = wilson(hw["x"], hw["n"])
        res.append(dict(hyp="H2", scope="pooled, within-model checks only (C1, C3)",
                        stat=f"{hw['x']}/{hw['n']} = {hw['x']/max(hw['n'],1):.3f} [{lo:.3f}, {hi:.3f}] vs 10%",
                        p_raw=stats.binomtest(hw["x"], hw["n"], 0.10, alternative="greater").pvalue if hw["n"] else 1.0))
        # H3: calibration flag predicts held-out failure (per intent), per model and pooled
        pool = np.zeros((2, 2))
        for m in self.models:
            t = np.zeros((2, 2))
            for i in self.intents:
                cfg = f"{i[:2]}-base"
                cal = [f"{i}-{x}" for x in ["lex1", "lex2", "syn1", "syn2", "ind1", "ind2"]
                       if self.by[f"{i}-{x}"]["split"] == "calibration"]
                held = [f"{i}-{x}" for x in ["lex1", "lex2", "syn1", "syn2", "ind1", "ind2"]
                        if self.by[f"{i}-{x}"]["split"] == "heldout"]
                def bad(pid, unstable_counts):
                    v = case_checks(self.runs, m, cfg, pid)
                    return any(v[c] is not None and (v[c][0] or (unstable_counts and v[c][1])) for c in ("C1", "C3"))
                flag = any(bad(p, True) for p in cal)
                fail = any(bad(p, False) for p in held)
                t[int(flag), int(fail)] += 1
            pool += t
            res.append(self._h3(t, self.label[m]))
        res.append(self._h3(pool, "pooled"))
        df = pd.DataFrame(res)
        # Holm over H1 (min over models, Bonferroni within), H2, H3 pooled
        fam = {"H1": min(1.0, min(h1p) * 3), "H2": p2, "H3": df[(df.hyp == "H3") & (df.scope == "pooled")].p_raw.iloc[0]}
        order = sorted(fam, key=fam.get)
        adj, prev = {}, 0
        for r_, h in enumerate(order):
            prev = max(prev, min(1.0, fam[h] * (len(order) - r_)))
            adj[h] = prev
        df["p_holm_family"] = df.hyp.map(adj)
        return self.save("hypothesis_tests", df)

    @staticmethod
    def _h3(t, scope):
        a, b, c, d = t[1, 1], t[1, 0], t[0, 1], t[0, 0]  # flagged&fail, flagged&ok, unflagged&fail, unflagged&ok
        p = stats.fisher_exact([[a, b], [c, d]], alternative="greater")[1]
        a_, b_, c_, d_ = (x + 0.5 for x in (a, b, c, d))
        rr = (a_ / (a_ + b_)) / (c_ / (c_ + d_))
        se = math.sqrt(1 / a_ - 1 / (a_ + b_) + 1 / c_ - 1 / (c_ + d_))
        return dict(hyp="H3", scope=scope,
                    stat=f"flagged {int(a)}/{int(a+b)} fail vs unflagged {int(c)}/{int(c+d)}; "
                         f"RR={rr:.2f} [{rr*math.exp(-1.96*se):.2f}, {rr*math.exp(1.96*se):.2f}]", p_raw=p)

    # ---------------------------------------------------------------- E2 ablation / attribution
    def ablation(self):
        rows = []
        for m in self.models:
            sets = {c: set() for c in ("C1", "C2", "C3")}
            allcases = 0
            for p in self.suite:
                cfg = f"{p['setup']}-base"
                allcases += 1
                for o in self.models:
                    if o == m:
                        continue
                    v = case_checks(self.runs, m, cfg, p["pid"], (o, cfg))
                    for c in sets:
                        if v[c] is not None and v[c][0]:
                            sets[c].add(p["pid"])
            u = set().union(*sets.values())
            for r in range(1, 4):
                for combo in itertools.combinations(sets, r):
                    cov = set().union(*(sets[c] for c in combo))
                    others = set().union(*(sets[c] for c in sets if c not in combo)) if r < 3 else set()
                    rows.append(dict(model=self.label[m], checks="+".join(combo), cases_caught=len(cov),
                                     share_of_all_failures=len(cov) / len(u) if u else float("nan"),
                                     missed_by_this_set=len(u - cov)))
            for c in sets:
                rest = set().union(*(sets[x] for x in sets if x != c))
                rows.append(dict(model=self.label[m], checks=f"only {c}", cases_caught=len(sets[c] - rest),
                                 share_of_all_failures=len(sets[c] - rest) / len(u) if u else float("nan"),
                                 missed_by_this_set=None))
        df = self.save("e2_check_ablation", pd.DataFrame(rows))
        # factorial attribution: which factor varies
        fr = []
        def rate(pairs):
            n = x = 0
            for a, b in pairs:
                for u, v in zip(a, b):
                    n += 1
                    x += not self.runs.same(u, v)
            return x, n
        prompt_only = []
        for m in self.models:
            for p in self.suite:
                if p["ptype"] != "canon":
                    prompt_only.append((self.runs.get(m, f"{p['setup']}-base", p["pid"]),
                                        self.runs.get(m, f"{p['setup']}-base", p["intent"] + "-canon")))
        model_only, both = [], []
        for a, b in itertools.permutations(self.models, 2):
            for p in self.suite:
                cfg = f"{p['setup']}-base"
                if p["ptype"] == "canon":
                    model_only.append((self.runs.get(a, cfg, p["pid"]), self.runs.get(b, cfg, p["pid"])))
                else:
                    both.append((self.runs.get(a, cfg, p["pid"]), self.runs.get(b, cfg, p["intent"] + "-canon")))
        for name, pairs in [("prompt only (model fixed)", prompt_only), ("model only (prompt fixed)", model_only),
                            ("prompt and model", both)]:
            x, n = rate(pairs)
            fr.append(dict(factor=name, mismatch_rate=x / n, ci=_ci(x, n), runs=n))
        self.save("e2_factorial", pd.DataFrame(fr))
        return df

    # ---------------------------------------------------------------- E4 seeded faults
    def _e4_inputs(self, runs, k, checks, tool_only=False):
        mod = self.ids[self.cfg["e4_model"]]
        a2 = self.ids["A2"]
        out = []
        for s in SETUPS:
            pids = [p["pid"] for p in e4_pids(self.suite) if p["setup"] == s]
            base = f"{s}-base"
            for f in ["F1", "F2", "F3", "F4", "F5", "F6"]:
                cand, cm = (f"{s}-{f}", mod) if f != "F6" else (base, a2)
                out.append(dict(setup=s, kind="fault", fault=f, cand=cand, cmodel=cm, base=base, bmodel=mod, pids=pids))
            for c in (1, 2, 3):
                out.append(dict(setup=s, kind="control", fault="ctrl", cand=f"{s}-ctrl{c}", cmodel=mod,
                                base=base, bmodel=mod, pids=pids))
        return out

    def e4(self, runs=None, k=2, checks=("C1", "C2", "C3"), tau_mode="calibrated", name="e4_detail"):
        runs = runs or self.runs_e4
        items = self._e4_inputs(runs, k, checks)
        diffs = {}
        for it in items:
            r = release(runs, it["cmodel"], it["cand"], it["base"], it["pids"], 1e9, it["bmodel"], k, checks)
            it.update(r)
        ctrl = [it for it in items if it["kind"] == "control"]
        for it in items:
            if tau_mode == "calibrated":   # leave-one-setup-out so controls do not set their own threshold
                d = [c["diff"] for c in ctrl if c["setup"] != it["setup"]]
                it["tau"] = max(0.0, float(np.percentile(d, 95)))
            else:
                it["tau"] = float(tau_mode)
            it["blocked"] = bool(it["diff"] > it["tau"] or it["broke_valid"])
        df = pd.DataFrame([{k_: v for k_, v in it.items() if k_ not in ("pids",)} for it in items])
        if name:
            self.save(name, df)
        return df

    @staticmethod
    def e4_rates(df):
        f, c = df[df.kind == "fault"], df[df.kind == "control"]
        return dict(detection=f.blocked.mean(), det_ci=_ci(int(f.blocked.sum()), len(f)),
                    fp=c.blocked.mean(), fp_ci=_ci(int(c.blocked.sum()), len(c)))

    def e4_all(self):
        df = self.e4()
        main = self.e4_rates(df)
        bt = [dict(fault=f, detected=int(g.blocked.sum()), of=len(g), rate=g.blocked.mean())
              for f, g in df[df.kind == "fault"].groupby("fault")]
        self.save("e4_by_fault", pd.DataFrame(bt))
        # attribution: which check fired, per fault type (share of failing cases)
        att = []
        for it in self._e4_inputs(self.runs_e4, 2, None):
            if it["kind"] != "fault":
                continue
            cnt = dict(C1=0, C2=0, C3=0)
            for pid in it["pids"]:
                v = case_checks(self.runs_e4, it["cmodel"], it["cand"], pid, (it["bmodel"], it["base"]))
                for c in cnt:
                    cnt[c] += bool(v[c] and v[c][0])
            att.append(dict(setup=it["setup"], fault=it["fault"], n_cases=len(it["pids"]), **cnt))
        a = pd.DataFrame(att).groupby("fault")[["n_cases", "C1", "C2", "C3"]].sum().reset_index()
        self.save("e4_attribution", a)
        # component ablations of the framework
        rows = [dict(variant="full framework (k=2, normalised, calibrated tau)", **main)]
        for name, kw in [("failure rule k=1 (any failing run)", dict(k=1)),
                         ("drop C2 (no cross-configuration check)", dict(checks=("C1", "C3"))),
                         ("drop C3 (no structural check)", dict(checks=("C1", "C2"))),
                         ("drop C1 (no semantic check)", dict(checks=("C2", "C3"))),
                         ("tau = 0 (no calibration)", dict(tau_mode=0.0)),
                         ("tau = 0.10 fixed", dict(tau_mode=0.10))]:
            rows.append(dict(variant=name, **self.e4_rates(self.e4(name=None, **kw))))
        for name, kw in [("no argument normalisation (raw string compare)", dict(normaliser=raw_value)),
                         ("tool name only (no argument equivalence)", dict(tool_only=True))]:
            r2 = Runs(self.core + self.e4rec, self.by, max_reps=self.e4_reps, **kw)
            rows.append(dict(variant=name, **self.e4_rates(self.e4(runs=r2, name=None))))
        self.save("e4_component_ablation", pd.DataFrame(rows))
        return df

    def run_all(self):
        self.core_metrics(); self.scr_by_type(); self.cross_model(); self.run_stability(); self.stability_scores()
        det, e1 = self.baselines()
        self.hypotheses(e1)
        self.ablation()
        self.e4_all()
        json.dump(self.summary, open(os.path.join(self.dir, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    import sys
    Study(mock="--mock" in sys.argv).run_all()
    print("tables written")
