"""TriggerCheck: checks C1-C3, failure rule, stability score, TFR and release rule (Phase 2, 3.6)."""
import math
from collections import defaultdict

import jsonschema

from .faults import make_config
from .normalize import args_equivalent, comparable_args, norm_value
from .suite import TOOLS, tool_schemas


class Runs:
    """Annotated run records with lookup by (model, config, pid, rep)."""

    def __init__(self, records, suite_by_pid, normaliser=norm_value, tool_only=False, max_reps=None):
        self.suite, self.tool_only, self.max_reps = suite_by_pid, tool_only, max_reps
        self.rows, self.idx = [], {}
        schema_cache = {}
        for r in records:
            p = suite_by_pid[r["pid"]]
            fault = r.get("fault")
            cfg = make_config(p["setup"], fault)
            base = TOOLS[p["setup"]]
            tool = r["tool"]
            valid = False
            if r["outcome"] == "call" and tool in cfg["tools"]:
                key = (p["setup"], fault)
                if key not in schema_cache:
                    schema_cache[key] = {s["function"]["name"]: s["function"]["parameters"]
                                         for s in tool_schemas(cfg["tools"])}
                try:
                    jsonschema.validate(r["args"], schema_cache[key][tool])
                    valid = True
                except jsonschema.ValidationError:
                    pass
            ca = None
            if r["outcome"] == "call" and tool in base:
                ca = comparable_args(base[tool], r["args"], cfg["alias"].get(tool), normaliser)
            exp = comparable_args(base[p["tool"]], p["args"], None, normaliser)
            tool_ok = tool == p["tool"]
            full_ok = tool_ok and (tool_only or (ca is not None and args_equivalent(base[p["tool"]], ca, exp)))
            row = dict(r, valid=valid, tool_ok=tool_ok, full_ok=full_ok, ca=ca, intent=p["intent"],
                       setup=p["setup"], ptype=p["ptype"], family=p["family"], split=p["split"])
            self.rows.append(row)
            self.idx[(r["model"], r["config"], r["pid"], r["rep"], r["temp"])] = row

    def get(self, model, config, pid, temp=0.0):
        out = []
        for rep in range(1, (self.max_reps or 19) + 1):
            row = self.idx.get((model, config, pid, rep, temp))
            if row is None:
                break
            out.append(row)
        return out

    def same(self, a, b):
        if a["tool"] != b["tool"]:
            return False
        if a["tool"] is None or self.tool_only:
            return True
        spec = TOOLS[a["setup"]].get(a["tool"])
        if spec is None or a["ca"] is None or b["ca"] is None:
            return a["args"] == b["args"]
        return args_equivalent(spec, a["ca"], b["ca"])


def _fail(flags, k):
    n = sum(flags)
    k = min(k, len(flags))  # with fewer than 3 repeats the rule scales down (1 repeat: 1-of-1)
    return n >= k, (n > 0 and n < k)


def c1(runs, model, config, pid, k=2):
    """Paraphrase vs canonical prompt of the same intent, same model and configuration."""
    p = runs.suite[pid]
    if p["ptype"] == "canon":
        return None
    a, b = runs.get(model, config, pid), runs.get(model, config, p["intent"] + "-canon")
    if not a or not b:
        return None
    return _fail([not runs.same(x, y) for x, y in zip(a, b)], k)


def c2(runs, model_a, cfg_a, model_b, cfg_b, pid, k=2):
    """Identical prompt on two configurations (two models, versions, or baseline/candidate)."""
    a, b = runs.get(model_a, cfg_a, pid), runs.get(model_b, cfg_b, pid)
    if not a or not b:
        return None
    return _fail([not runs.same(x, y) for x, y in zip(a, b)], k)


def c3(runs, model, config, pid, k=2):
    a = runs.get(model, config, pid)
    if not a:
        return None
    return _fail([not x["valid"] for x in a], k)


def case_checks(runs, model, config, pid, ref=None, k=2):
    """Verdicts for one prompt case. ref=(model, config) enables C2 against that configuration."""
    res = dict(C1=c1(runs, model, config, pid, k), C3=c3(runs, model, config, pid, k), C2=None)
    if ref is not None:
        res["C2"] = c2(runs, model, config, ref[0], ref[1], pid, k)
    return res


def case_failed(v, checks=("C1", "C2", "C3")):
    return any(v[c] is not None and v[c][0] for c in checks)


def tfr(runs, model, config, pids, ref=None, k=2, checks=("C1", "C2", "C3")):
    """Share of prompt cases failing at least one check, plus the failing case ids."""
    fails, n = [], 0
    for pid in pids:
        v = case_checks(runs, model, config, pid, ref, k)
        if all(v[c] is None for c in checks):
            continue
        n += 1
        if case_failed(v, checks):
            fails.append(pid)
    return (len(fails) / n if n else float("nan")), fails, n


def stability(runs, model, config, intent):
    """Share of the intent's 7 prompts x runs that are fully correct and schema-valid."""
    rows = [x for pid in (f"{intent}-{t}" for t in ["canon", "lex1", "lex2", "syn1", "syn2", "ind1", "ind2"])
            for x in runs.get(model, config, pid)]
    return sum(x["full_ok"] and x["valid"] for x in rows) / len(rows) if rows else float("nan")


def valid_case(runs, model, config, pid, k=2):
    a = runs.get(model, config, pid)
    return bool(a) and sum(x["valid"] for x in a) >= min(k, len(a))


def release(runs, model, cand_cfg, base_cfg, pids, tau, base_model=None, k=2,
            checks=("C1", "C2", "C3")):
    """Release rule. Candidate is the candidate configuration on `model` (or on another model for F6).
    Blocks if TFR(candidate vs baseline) exceeds TFR(baseline) by > tau, or any previously
    schema-valid case becomes invalid (the latter needs C3 to be active)."""
    base_model = base_model or model
    t_base, _, _ = tfr(runs, base_model, base_cfg, pids, k=k, checks=tuple(c for c in checks if c != "C2"))
    t_cand, _, _ = tfr(runs, model, cand_cfg, pids, ref=(base_model, base_cfg), k=k, checks=checks)
    broke = [pid for pid in pids if "C3" in checks and valid_case(runs, base_model, base_cfg, pid, k)
             and runs.get(model, cand_cfg, pid) and not valid_case(runs, model, cand_cfg, pid, k)]
    return dict(tfr_base=t_base, tfr_cand=t_cand, diff=t_cand - t_base, broke_valid=len(broke),
                blocked=bool((t_cand - t_base) > tau or broke))


# ----------------------------------------------------------------- statistics helpers
def wilson(x, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 2
    p = x / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    cats = set(a) | set(b)
    pe = sum((sum(x == c for x in a) / n) * (sum(y == c for y in b) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
