"""Argument normalisation and equivalence (Phase 2, Section 3.3)."""
import ast
import datetime as dt
import operator
import re

from .suite import TODAY

_TODAY = dt.date.fromisoformat(TODAY)
_UNIT = {
    "km": "kilometer", "kms": "kilometer", "kilometer": "kilometer", "kilometers": "kilometer",
    "kilometre": "kilometer", "kilometres": "kilometer",
    "mi": "mile", "mile": "mile", "miles": "mile",
    "f": "fahrenheit", "°f": "fahrenheit", "fahrenheit": "fahrenheit", "degrees fahrenheit": "fahrenheit",
    "c": "celsius", "°c": "celsius", "celsius": "celsius", "degrees celsius": "celsius", "centigrade": "celsius",
}
_ENUM = {"max": "largest", "maximum": "largest", "largest": "largest", "highest": "largest",
         "biggest": "largest", "greatest": "largest", "min": "smallest", "minimum": "smallest",
         "smallest": "smallest", "lowest": "smallest", "least": "smallest"}
_STOP = set("a an the of to in on at for and or is are be me my i it that this with by from as".split())
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos, ast.Mod: operator.mod}
_WD = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def _num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r"-?\d+(?:\.\d+)?", str(v).replace(",", ""))
    return float(m.group()) if m else None


def _eval(node):
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError


def _expr(v):
    s = str(v).lower().replace("×", "*").replace("÷", "/").replace("^", "**").replace("x", "*")
    s = re.sub(r"\s+", "", s)
    try:
        return ("val", round(float(_eval(ast.parse(s, mode="eval"))), 6))
    except Exception:
        return ("raw", s)


def _date(v):
    s = str(v).strip().lower()
    if s in ("today",):
        return _TODAY.isoformat()
    if s == "tomorrow":
        return (_TODAY + dt.timedelta(days=1)).isoformat()
    if s in _WD:
        d = (_WD.index(s) - _TODAY.weekday()) % 7 or 7
        return (_TODAY + dt.timedelta(days=d)).isoformat()
    for f in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d/%m/%Y", "%d %B %Y", "%B %d, %Y", "%B %d %Y", "%d %b %Y"):
        try:
            return dt.datetime.strptime(s.title() if "%B" in f or "%b" in f else s, f).date().isoformat()
        except ValueError:
            pass
    return None


def _time(v):
    s = str(v).strip().lower().replace(".", "")
    m = re.fullmatch(r"(\d{1,2})(?::(\d{2}))?(?::\d{2})?\s*(am|pm)?", s)
    if not m:
        return None
    h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
    if ap == "pm" and h < 12:
        h += 12
    if ap == "am" and h == 12:
        h = 0
    return f"{h:02d}:{mi:02d}" if h < 24 and mi < 60 else None


def _datetime(v):
    s = str(v).strip().replace("T", " ")
    m = re.match(r"(\d{4}-\d{2}-\d{2})[ ]+(.+)$", s)
    if m:
        d, t = _date(m.group(1)), _time(re.sub(r"(z|[+-]\d{2}:?\d{2})$", "", m.group(2).strip().lower()))
        if d and t:
            return f"{d} {t}"
    return None


def _text(v):
    toks = re.findall(r"[a-z0-9@.]+", str(v).lower())
    return frozenset(t.strip(".") for t in toks if t.strip(".") not in _STOP)


def norm_value(kind, v):
    """Canonical, comparable form of one argument value. Never raises."""
    try:
        if kind == "num":
            n = _num(v)
            return ("num", round(n, 6)) if n is not None else ("raw", str(v).lower())
        if kind == "numlist":
            if isinstance(v, str):
                v = re.findall(r"-?\d+(?:\.\d+)?", v)
            return ("nums", tuple(sorted(_num(x) for x in v)))
        if kind == "unit":
            s = re.sub(r"\s+", " ", str(v).strip().lower())
            return ("unit", _UNIT.get(s, s))
        if kind == "expr":
            return _expr(v)
        if kind == "enum":
            s = str(v).strip().lower()
            return ("enum", _ENUM.get(s, s))
        if kind == "date":
            d = _date(v)
            return ("date", d) if d else ("raw", str(v).lower())
        if kind == "time":
            t = _time(v)
            return ("time", t) if t else ("raw", str(v).lower())
        if kind == "datetime":
            d = _datetime(v)
            return ("dt", d) if d else ("raw", str(v).lower())
        if kind == "email":
            return ("str", str(v).strip().lower())
        if kind == "text":
            return ("text", _text(v))
        return ("str", re.sub(r"[^\w\s]", "", re.sub(r"\s+", " ", str(v).strip().lower())))
    except Exception:
        return ("raw", str(v).lower())


def raw_value(kind, v):
    """Ablation: no normalisation, exact string comparison."""
    return ("raw", str(v))


def values_equal(a, b):
    if a[0] == "text" and b[0] == "text":
        if not a[1] and not b[1]:
            return True
        u = len(a[1] | b[1])
        return u > 0 and len(a[1] & b[1]) / u >= 0.5
    if a[0] == "num" and b[0] == "num":
        return abs(a[1] - b[1]) < 1e-6
    return a == b


def tool_params(tool_spec):
    return [p for p in tool_spec["params"] if p["required"]]


def comparable_args(tool_spec, args, alias=None, normaliser=norm_value):
    """Map raw model args to {canonical name: normalised value} for the required params."""
    alias = alias or {}
    args = {alias.get(k, k): v for k, v in (args or {}).items()}
    out = {}
    for p in tool_params(tool_spec):
        if p["name"] in args:
            out[p["name"]] = normaliser(p["kind"], args[p["name"]])
    return out


def args_equivalent(tool_spec, a, b):
    """a, b: output of comparable_args for the same tool."""
    sym = tool_spec.get("symmetric")
    names = {p["name"] for p in tool_params(tool_spec)}
    if sym and all(s in a and s in b for s in sym):
        va = sorted(map(repr, (a[s] for s in sym)))
        vb = sorted(map(repr, (b[s] for s in sym)))
        if va != vb:
            return False
        names -= set(sym)
    for n in names:
        if n not in a or n not in b or not values_equal(a[n], b[n]):
            return False
    return True
