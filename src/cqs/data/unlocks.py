"""Scheduled token unlocks (round 21) from the DefiLlama emissions adapters, read without running their code.

Source: the DefiLlama emissions adapters (TypeScript, one file per protocol). The DefiLlama repository and API are
not reachable from the research container, so the build reads the public GitHub mirror
Omni-Chain-Protocols/emissions-adapters at a pinned commit (SOURCE). `tools/ts_ast_dump.js` only parses each file
into a JSON syntax tree; this module evaluates the tree with a restricted evaluator that knows arithmetic, literals,
arrays, objects, single-expression functions and the documented schedule helpers with the semantics of the
repository's adapters/manual.ts and utils/time.ts. Anything else (on-chain adapters, queries, loops) is
unsupported, and its section is left out. Nothing from the repository is executed.

A schedule entry is a cliff (amount at start), a step (`steps` amounts, the i-th at start + (i + 1) x stepDuration,
as in utils/convertToRawData.ts) or a linear stream (continuous, never an event). Insider sections are those in the
"insiders" and "privateSale" categories (team, advisors, contributors, investors). Times are UTC.

The schedules are those documented at the pinned commit, so a schedule changed after an event (an extended
vesting, a delayed cliff) appears in its final form: the data is not strictly point-in-time.

    python -m cqs.data.unlocks build --repo <checkout of the mirror at SOURCE["commit"]>
        -> research/data/unlock_insider_days.csv and research/data/unlock_source.json
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

from cqs import config

SOURCE = {"repository": "https://github.com/Omni-Chain-Protocols/emissions-adapters",
          "mirror_of": "DefiLlama/emissions-adapters", "branch": "master",
          "commit": "dab77cb4af43dd51a3dbbda393fd8e8e2a072f84", "commit_date": "2026-04-01T08:02:08-04:00"}
INSIDER_CATEGORIES = ("insiders", "privateSale")
PERIOD = {"year": 31556926, "month": 2629743, "week": 604800, "day": 86400, "hour": 3600, "minute": 60}
NOW = 1775001600.0          # 2026-04-01 00:00 UTC, the source commit day: the "now" of helpers that cap at the present
DUMP_JS = Path(config.REPO_ROOT) / "tools" / "ts_ast_dump.js"


def research_data_dir() -> Path:
    return Path(config.REPO_ROOT) / "research" / "data"


def days_path() -> Path:
    return research_data_dir() / "unlock_insider_days.csv"


def map_path() -> Path:
    return research_data_dir() / "unlock_token_map.csv"


def source_path() -> Path:
    return research_data_dir() / "unlock_source.json"


# ------------------------------------------------------------------ restricted evaluator
class Unsupported(Exception):
    pass


class _Fn:
    def __init__(self, name, bound=None):
        self.name, self.bound = name, bound


class _Opaque:
    def __init__(self, why):
        self.why = why


class _Func:
    def __init__(self, params, body, env):
        self.params, self.body, self.env = params, body, env


class _Date:
    def __init__(self, ms):
        self.ms = ms


def _utc(y, m, d, hh=0, mm=0, ss=0.0) -> float:
    return calendar.timegm((int(y), int(m), int(d), int(hh), int(mm), 0, 0, 0, 0)) + float(ss)


_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::(\d{2}(?:\.\d+)?))?(Z|[+-]\d{2}:?\d{2})?)?$")
_SLASH = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$")


def date_parse_ms(s: str) -> float:
    """JavaScript Date parsing for ISO dates and date-times (no zone read as UTC, the runner's zone) and
    YYYY/MM/DD (UTC). Other forms are unsupported."""
    s = s.strip()
    m = _ISO.match(s)
    if m:
        y, mo, d, hh, mi, ss, tz = m.groups()
        t = _utc(y, mo, d, hh or 0, mi or 0, float(ss or 0))
        if tz and tz != "Z":
            sign = 1 if tz[0] == "+" else -1
            t -= sign * (int(tz[1:3]) * 3600 + int(tz[-2:]) * 60)
        return t * 1000.0
    m = _SLASH.match(s)
    if m:
        return _utc(*m.groups()) * 1000.0
    raise Unsupported(f"date format {s!r}")


def _date_part(inp: str, fmt: str, key: str) -> str:
    r = inp[fmt.index(key): fmt.rindex(key) + 1]
    if key in ("d", "m") and len(r) == 1:
        return "0" + r
    if key == "y" and len(r) == 2:
        return "20" + r
    return r


def string_to_timestamp(s: str, fmt: str = "YYYY/MM/DD") -> float:
    """utils/time.ts stringToTimestamp: the year, month and day are cut at the positions of y, m, d in `fmt`."""
    f = fmt.lower()
    y, m, d = (_date_part(s, f, k) for k in "ymd")
    try:
        return _utc(int(y), int(m), int(d))
    except (ValueError, OverflowError):
        raise Unsupported(f"{s} not in format {fmt}")


def normalize_time(t, fmt=None):
    """utils/time.ts normalizeTime: numbers pass; a 10-digit string without separators is seconds; else a date."""
    if not isinstance(t, str):
        return t
    if not re.search(r"[/-]", t) and len(t) == 10:
        return float(int(t))
    return string_to_timestamp(t, fmt if fmt is not None else "YYYY/MM/DD")


def manual_step(start, step_duration, steps, amount, fmt=None) -> dict:
    return {"type": "step", "start": normalize_time(start, fmt), "stepDuration": normalize_time(step_duration, fmt),
            "steps": steps, "amount": amount}


def manual_cliff(start, amount, fmt=None) -> dict:
    return {"type": "cliff", "start": normalize_time(start, fmt), "amount": amount}


def manual_linear(start, end, amount, fmt=None) -> dict:
    return {"type": "linear", "start": normalize_time(start, fmt), "end": normalize_time(end, fmt), "amount": amount}


def manual_log(start, end, amount, period_length, pct_decrease, converging=True, pct_first=None, fmt=None) -> list:
    sections, this_start = [], normalize_time(start, fmt)
    periods = (normalize_time(end, fmt) - this_start) / period_length
    working, total, i = 100.0, 0.0, 1
    while i < periods:
        q = amount * (pct_first / 100) if (pct_first and i == 1) else working * (1 - pct_decrease / 100)
        sections.append(manual_linear(this_start, this_start + period_length, q))
        total += q
        working = q
        this_start += period_length
        i += 1
    if converging and total:
        for s in sections:
            s["amount"] *= amount / total
    return sections


def _num(t: str) -> float:
    t = t.replace("_", "")
    if re.match(r"^0[xX]", t):
        return float(int(t, 16))
    if re.match(r"^0[bB]", t):
        return float(int(t[2:], 2))
    if re.match(r"^0[oO]", t):
        return float(int(t[2:], 8))
    return float(t)


def _js_str(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else repr(v)
    if v is None:
        return "undefined"
    if isinstance(v, str):
        return v
    raise Unsupported("string conversion")


_BUILTINS = {"manualCliff", "manualStep", "manualLinear", "manualLog", "normalizeTime", "readableToSeconds",
             "stringToTimestamp", "unixTimestampNow", "months", "years", "Number", "parseInt", "parseFloat",
             "isFuture"}
_MATH = {"floor": math.floor, "ceil": math.ceil, "round": lambda x: math.floor(x + 0.5), "abs": abs, "min": min,
         "max": max, "pow": pow, "sqrt": math.sqrt, "trunc": math.trunc}
_BINOPS = {"MinusToken": lambda x, y: x - y, "AsteriskToken": lambda x, y: x * y, "SlashToken": lambda x, y: x / y,
           "PercentToken": lambda x, y: math.fmod(x, y), "AsteriskAsteriskToken": lambda x, y: x ** y,
           "LessThanToken": lambda x, y: x < y, "GreaterThanToken": lambda x, y: x > y,
           "LessThanEqualsToken": lambda x, y: x <= y, "GreaterThanEqualsToken": lambda x, y: x >= y,
           "EqualsEqualsEqualsToken": lambda x, y: x == y, "EqualsEqualsToken": lambda x, y: x == y,
           "ExclamationEqualsEqualsToken": lambda x, y: x != y}


def _call(f, args):
    if isinstance(f, _Func):
        env = dict(f.env)
        for i, p in enumerate(f.params):
            if p is not None:
                env[p] = args[i] if i < len(args) else None
        if f.body is None:
            raise Unsupported("function with statements")
        return evaluate(f.body, env)
    if not isinstance(f, _Fn):
        raise Unsupported("call of a non-function")
    n, a = f.name, list(args)
    if n == "manualCliff":
        return manual_cliff(*a[:3])
    if n == "manualStep":
        return manual_step(*a[:5])
    if n == "manualLinear":
        return manual_linear(*a[:4])
    if n == "manualLog":
        return manual_log(*a[:8])
    if n == "normalizeTime":
        return normalize_time(*a[:2])
    if n == "readableToSeconds":
        return float(math.floor(date_parse_ms(a[0]) / 1000))
    if n == "stringToTimestamp":
        return string_to_timestamp(*a[:2])
    if n == "unixTimestampNow":
        return NOW
    if n == "isFuture":
        return a[0] > NOW
    if n == "months":
        return round((a[0] + PERIOD["month"] * a[1]) / 86400) * 86400.0
    if n == "years":
        return round((a[0] + PERIOD["year"] * a[1]) / 86400) * 86400.0
    if n in ("Number", "parseFloat"):
        return float(a[0])
    if n == "parseInt":
        if isinstance(a[0], str):
            m = re.match(r"\s*-?\d+", a[0])
            if not m:
                raise Unsupported("parseInt")
            return float(int(m.group()))
        return float(int(a[0]))
    if n.startswith("period."):
        unit = {"months": "month", "weeks": "week", "years": "year", "days": "day"}[n.split(".")[1]]
        return float(PERIOD[unit] * a[0])
    if n.startswith("Math."):
        fn = _MATH.get(n.split(".")[1])
        if fn is None:
            raise Unsupported(n)
        return float(fn(*a))
    if n == "Date.UTC":
        y, mo = a[0], (a[1] if len(a) > 1 else 0)
        d, hh, mi = (list(a[2:]) + [1, 0, 0][len(a[2:]):])[:3] if len(a) > 2 else (1, 0, 0)
        return _utc(y, mo + 1, d, hh, mi) * 1000.0
    if n == "Date.now":
        return NOW * 1000.0
    if n in ("getTime", "valueOf"):
        return f.bound.ms
    raise Unsupported(f"call {n}")


def evaluate(node, env: dict):
    """Value of one syntax-tree node (see tools/ts_ast_dump.js) under `env` (name -> value)."""
    if node is None:
        return None
    k = node["k"]
    if k == "num":
        return _num(node["t"])
    if k == "str":
        return node["t"]
    if k == "tpl":
        return node["head"] + "".join(_js_str(evaluate(s["e"], env)) + s["lit"] for s in node["spans"])
    if k == "bool":
        return node["t"]
    if k == "null":
        return None
    if k == "id":
        t = node["t"]
        if t == "undefined":
            return None
        if t in env:
            v = env[t]
            if isinstance(v, _Opaque):
                raise Unsupported(f"{t}: {v.why}")
            return v
        if t in ("periodToSeconds", "Math", "Date") or t in _BUILTINS:
            return _Fn(t)
        if t == "Infinity":
            return math.inf
        raise Unsupported(f"unknown identifier {t}")
    if k == "prop":
        o, name = evaluate(node["e"], env), node["name"]
        if isinstance(o, _Fn) and o.name == "periodToSeconds":
            if name in PERIOD:
                return float(PERIOD[name])
            if name in ("months", "weeks", "years", "days"):
                return _Fn("period." + name)
            raise Unsupported(f"periodToSeconds.{name}")
        if isinstance(o, _Fn) and o.name in ("Math", "Date"):
            return _Fn(f"{o.name}.{name}")
        if isinstance(o, _Date) and name in ("getTime", "valueOf"):
            return _Fn(name, bound=o)
        if isinstance(o, dict):
            return o.get(name)
        if isinstance(o, list) and name == "length":
            return float(len(o))
        raise Unsupported(f"property {name}")
    if k == "elem":
        o, i = evaluate(node["e"], env), evaluate(node["i"], env)
        if isinstance(o, list) and isinstance(i, float):
            return o[int(i)]
        if isinstance(o, dict):
            return o.get(i if isinstance(i, str) else _js_str(i))
        raise Unsupported("element access")
    if k == "call":
        f = evaluate(node["e"], env)
        args = []
        for a in node["args"]:
            if a["k"] == "spread":
                args.extend(evaluate(a["e"], env))
            else:
                args.append(evaluate(a, env))
        return _call(f, args)
    if k == "new":
        if node["e"] == {"k": "id", "t": "Date"}:
            args = [evaluate(a, env) for a in node["args"]]
            if len(args) == 1 and isinstance(args[0], str):
                return _Date(date_parse_ms(args[0]))
            if len(args) == 1 and isinstance(args[0], float):
                return _Date(args[0])
        raise Unsupported("new")
    if k == "bin":
        op = node["op"]
        if op == "AmpersandAmpersandToken":
            left = evaluate(node["l"], env)
            return evaluate(node["r"], env) if left else left
        if op == "BarBarToken":
            left = evaluate(node["l"], env)
            return left if left else evaluate(node["r"], env)
        if op == "QuestionQuestionToken":
            left = evaluate(node["l"], env)
            return left if left is not None else evaluate(node["r"], env)
        left, right = evaluate(node["l"], env), evaluate(node["r"], env)
        if op == "PlusToken":
            if isinstance(left, str) or isinstance(right, str):
                return _js_str(left) + _js_str(right)
            return left + right
        left = left.ms if isinstance(left, _Date) else left
        right = right.ms if isinstance(right, _Date) else right
        if op not in _BINOPS:
            raise Unsupported(op)
        try:
            return _BINOPS[op](left, right)
        except (TypeError, ZeroDivisionError):
            raise Unsupported(f"operands of {op}")
    if k == "pre":
        v = evaluate(node["e"], env)
        if node["op"] == "MinusToken":
            return -v
        if node["op"] == "PlusToken":
            return float(v)
        if node["op"] == "ExclamationToken":
            return not v
        raise Unsupported(node["op"])
    if k == "cond":
        return evaluate(node["a"], env) if evaluate(node["c"], env) else evaluate(node["b"], env)
    if k == "arr":
        out = []
        for e in node["el"]:
            if e and e["k"] == "spread":
                out.extend(evaluate(e["e"], env))
            else:
                out.append(evaluate(e, env))
        return out
    if k == "obj":
        out = {}
        for p in node["props"]:
            if p["k"] == "spread":
                v = evaluate(p["e"], env)
                if not isinstance(v, dict):
                    raise Unsupported("object spread")
                out.update(v)
            elif p["k"] == "pa":
                name = p["name"]
                if isinstance(name, dict):
                    name = _js_str(evaluate(name["computed"], env))
                try:
                    out[name] = evaluate(p["v"], env)
                except Unsupported as e:
                    out[name] = _Opaque(str(e))
            else:
                out[str(p.get("name"))] = _Opaque(p.get("what"))
        return out
    if k == "fn":
        return _Func(node.get("params") or [], node.get("body"), env)
    raise Unsupported(f"node {node.get('what', k)}")


_ERRORS = (Unsupported, TypeError, KeyError, IndexError, ValueError, AttributeError, OverflowError)


def is_entry(r) -> bool:
    return isinstance(r, dict) and r.get("type") in ("cliff", "step", "linear") and isinstance(r.get("amount"), float) \
        and math.isfinite(r["amount"]) and isinstance(r.get("start"), float)


def flatten(v, depth: int = 0) -> tuple[list, int]:
    """Schedule entries of a section value and the number of parts that could not be evaluated."""
    if depth > 8:
        return [], 1
    if isinstance(v, _Opaque):
        return [], 1
    if isinstance(v, _Func):
        try:
            return flatten(_call(v, [False]), depth + 1)
        except _ERRORS:
            return [], 1
    if isinstance(v, list):
        res, un = [], 0
        for e in v:
            a, b = flatten(e, depth + 1)
            res += a
            un += b
        return res, un
    if is_entry(v):
        return [v], 0
    if isinstance(v, dict) and isinstance(v.get("components"), list):       # V2 section: components with fetch()
        res, un = [], 0
        for c in v["components"]:
            if not isinstance(c, dict) or "fetch" not in c:
                un += 1
                continue
            a, b = flatten(c["fetch"], depth + 1)
            if not c.get("isTBD"):
                res += a
            un += b
        return res, un
    return [], 1


def _plain(v):
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items() if not isinstance(x, (_Opaque, _Func, _Fn, _Date))}
    if isinstance(v, list):
        return [_plain(x) for x in v if not isinstance(x, (_Opaque, _Func, _Fn, _Date))]
    return v


_MODULES = {"../adapters/manual": {"manualCliff", "manualStep", "manualLinear", "manualLog"},
            "../utils/time": {"periodToSeconds", "normalizeTime", "readableToSeconds", "stringToTimestamp",
                              "unixTimestampNow", "months", "years", "isFuture"},
            "../types/adapters": None, "../utils/constants": None}


def evaluate_file(rec: dict) -> dict:
    """One parsed adapter file -> {file, categories, sections: {name: (entries, unavailable)}, documented, token}.
    Imports from modules other than the documented helpers are opaque, so sections built on them are unavailable."""
    env: dict = {}
    export = None
    for s in rec["stmts"]:
        if s["k"] == "import":
            allowed = _MODULES.get(s["from"].replace("'", ""), "stub")
            for n in s["names"]:
                if allowed == "stub" or (allowed is not None and n not in allowed):
                    env[n] = _Opaque(f"import from {s['from']}")
        elif s["k"] == "const":
            try:
                env[s["name"]] = evaluate(s["v"], env)
            except _ERRORS as e:
                env[s["name"]] = _Opaque(str(e)[:80])
        elif s["k"] == "function":
            env[s["name"]] = _Opaque("function declaration")
        elif s["k"] == "export":
            try:
                export = evaluate(s["v"], env)
            except _ERRORS:
                export = None
    out = {"file": rec["file"], "evaluated": isinstance(export, dict), "categories": {}, "sections": {},
           "documented": {}, "token": None}
    if not isinstance(export, dict):
        return out
    meta = export.get("meta")
    if isinstance(meta, dict) and isinstance(meta.get("token"), str):
        out["token"] = meta["token"]
    cats = export.get("categories")
    out["categories"] = _plain(cats) if isinstance(cats, dict) else {}
    for key, v in export.items():
        if key in ("meta", "categories"):
            continue
        if key == "documented":
            if isinstance(v, dict):
                for dk, dv in v.items():
                    if dk != "replaces":
                        out["documented"][dk] = flatten(dv)
            continue
        out["sections"][key] = flatten(v)
    return out


def insider_days(ev: dict, categories=INSIDER_CATEGORIES) -> pd.DataFrame:
    """UTC day -> summed cliff and step amounts of the insider sections of one evaluated file (linear entries are
    never events). A section that has no entries uses its `documented` replacement when there is one.
    Columns: day, amount, entries."""
    names = set()
    for c in categories:
        names |= set(ev["categories"].get(c) or [])
    rows = []
    for n in sorted(names):
        entries = (ev["sections"].get(n) or ([], 0))[0] or (ev["documented"].get(n) or ([], 0))[0]
        for x in entries:
            if x["type"] == "cliff":
                ts = [x["start"]]
            elif x["type"] == "step":
                ts = [x["start"] + (i + 1) * x["stepDuration"] for i in range(int(x["steps"]))]
            else:
                continue
            rows += [(pd.Timestamp(int(t), unit="s", tz="UTC").floor("D"), float(x["amount"])) for t in ts]
    if not rows:
        return pd.DataFrame({"day": pd.Series(dtype="datetime64[ns, UTC]"), "amount": pd.Series(dtype=float),
                             "entries": pd.Series(dtype=int)})
    df = pd.DataFrame(rows, columns=["day", "amount"])
    return df.groupby("day").agg(amount=("amount", "sum"), entries=("amount", "size")).reset_index()


# ------------------------------------------------------------------ build and load
def parse_repo(repo: Path) -> list[dict]:
    """Parse (never execute) every protocols/*.ts of a checkout with tools/ts_ast_dump.js."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ast.jsonl"
        subprocess.run(["node", str(DUMP_JS), str(Path(repo) / "protocols"), str(out)], check=True,
                       capture_output=True, text=True, timeout=600)
        return [json.loads(line) for line in out.read_text().splitlines() if line.strip()]


def build(repo: Path) -> dict:
    """Write research/data/unlock_insider_days.csv (protocol, day, amount, entries) and unlock_source.json for the
    protocols of the token map."""
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != SOURCE["commit"]:
        raise SystemExit(f"checkout is at {head}, expected {SOURCE['commit']}")
    tmap = load_map()
    recs = parse_repo(repo)
    evaluated = [evaluate_file(r) for r in recs]
    frames, report = [], {"protocols_parsed": len(recs), "evaluated": sum(e["evaluated"] for e in evaluated)}
    by_file = {e["file"]: e for e in evaluated}
    missing, empty = [], []
    for proto in tmap.index:
        e = by_file.get(proto)
        if e is None or not e["evaluated"]:
            missing.append(proto)
            continue
        d = insider_days(e)
        if d.empty:
            empty.append(proto)
            continue
        frames.append(d.assign(protocol=proto))
    days = pd.concat(frames, ignore_index=True)[["protocol", "day", "amount", "entries"]]
    days["day"] = days["day"].dt.strftime("%Y-%m-%d")
    days.to_csv(days_path(), index=False)
    report |= {"map_protocols": int(len(tmap)), "not_evaluated": missing, "no_insider_cliff_or_step": empty,
               "protocols_with_days": int(days["protocol"].nunique()), "rows": int(len(days))}
    source_path().write_text(json.dumps(SOURCE | {"build": report}, indent=1))
    return report


def load_map() -> pd.Series:
    """protocol (adapter file name) -> Binance base asset, written from names only (research/data)."""
    m = pd.read_csv(map_path(), comment="#")
    return m.set_index("protocol")["base"]


def fingerprint() -> str:
    """Hash of the committed unlock files (token map and insider days) behind a run."""
    h = hashlib.sha256()
    for path in (map_path(), days_path()):
        h.update(path.read_bytes())
    return h.hexdigest()[:16]


def load_days() -> pd.DataFrame:
    d = pd.read_csv(days_path())
    d["day"] = pd.to_datetime(d["day"], utc=True)
    return d


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cqs.data.unlocks")
    ap.add_argument("command", choices=["build"])
    ap.add_argument("--repo", required=True, help="checkout of the emissions-adapters mirror at SOURCE['commit']")
    a = ap.parse_args(argv)
    print(json.dumps(build(Path(a.repo)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
