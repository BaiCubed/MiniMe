#!/usr/bin/env python3
"""Stage-3 dev metrics: compare step-level JSONL logs on identical episodes.

Usage:
  python scripts/stage3/dev_metrics.py --logs name1=path1.jsonl name2=path2.jsonl ... \
      [--ref name] [--out report.md]

Computes, on the intersection of (user, episode, step) keys present in every log:
  CSR (exp decay, alpha=0.6, AndroidIntent formula), SSR, TypeAcc, Step0AppAcc,
  prompt tokens/step, macro-user CSR, and paired per-user sign-flip tests vs --ref.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def _w(L: int, alpha: float = 0.6) -> list[float]:
    raw = [math.exp(-alpha * k) for k in range(L)]
    s = sum(raw)
    return [r / s * L for r in raw]


def load(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    out: dict[tuple[str, str, int], dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            out[(str(d["user_id"]), str(d["episode_id"]), int(d["step_idx"]))] = d
    return out


def _f(x: Any) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def episode_table(recs: dict, keys: set) -> dict[tuple[str, str], list[int]]:
    eps: dict[tuple[str, str], dict[int, int]] = defaultdict(dict)
    for k in keys:
        eps[(k[0], k[1])][k[2]] = int(_f(recs[k].get("step_success")))
    return {e: [v[i] for i in sorted(v)] for e, v in eps.items()}


def csr_of(ep_outcomes: list[list[int]]) -> float:
    num = den = 0.0
    for outs in ep_outcomes:
        w = _w(len(outs))
        num += sum(wi * o for wi, o in zip(w, outs))
        den += len(outs)
    return num / den if den else 0.0


def metrics(recs: dict, keys: set) -> dict[str, Any]:
    eps = episode_table(recs, keys)
    by_user: dict[str, list[list[int]]] = defaultdict(list)
    for (u, _), outs in eps.items():
        by_user[u].append(outs)
    s0 = [k for k in keys if k[2] == 0]
    s0_app = [k for k in s0 if "open_app" in str(recs[k].get("gt_action"))]
    return {
        "CSR": 100 * csr_of(list(eps.values())),
        "MacroUserCSR": 100 * sum(csr_of(v) for v in by_user.values()) / max(1, len(by_user)),
        "SSR": 100 * sum(_f(recs[k].get("step_success")) for k in keys) / max(1, len(keys)),
        "SSR_after0": 100
        * sum(_f(recs[k].get("step_success")) for k in keys if k[2] > 0)
        / max(1, sum(1 for k in keys if k[2] > 0)),
        "TypeAcc": 100 * sum(_f(recs[k].get("type_match")) for k in keys) / max(1, len(keys)),
        "Step0AppAcc": 100 * sum(_f(recs[k].get("step_success")) for k in s0_app) / max(1, len(s0_app)),
        "PromptTok": sum(_f(recs[k].get("prompt_tokens")) for k in keys) / max(1, len(keys)),
        "per_user": {u: csr_of(v) for u, v in by_user.items()},
        "n_steps": len(keys),
        "n_eps": len(eps),
        "n_users": len(by_user),
    }


def paired(a: dict[str, float], b: dict[str, float], n_perm: int = 20000, seed: int = 0) -> dict[str, Any]:
    users = sorted(set(a) & set(b))
    d = [a[u] - b[u] for u in users]
    obs = sum(d) / len(d)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(x if rng.random() < 0.5 else -x for x in d) / len(d)
        if abs(s) >= abs(obs) - 1e-12:
            ge += 1
    return {
        "delta_pp": 100 * obs,
        "p": (ge + 1) / (n_perm + 1),
        "wins": sum(1 for x in d if x > 1e-9),
        "ties": sum(1 for x in d if abs(x) <= 1e-9),
        "losses": sum(1 for x in d if x < -1e-9),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--ref", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--lang", choices=["all", "zh", "en"], default="all",
                    help="restrict to episodes whose step-0 instruction is Chinese (zh, test-like) / English")
    args = ap.parse_args()

    named = []
    for item in args.logs:
        name, path = item.split("=", 1)
        named.append((name, load(Path(path))))
    keys = set.intersection(*[set(r) for _, r in named])
    if args.lang != "all":
        import re

        ref_recs = named[0][1]
        zh_eps = {(k[0], k[1]) for k in keys if k[2] == 0
                  and re.search(r"[\u4e00-\u9fff]", str(ref_recs[k].get("instruction", "")))}
        keys = {k for k in keys if ((k[0], k[1]) in zh_eps) == (args.lang == "zh")}
    for name, r in named:
        if len(r) != len(keys):
            print(f"[warn] {name}: {len(r)} steps, using {len(keys)} common steps")
    res = {name: metrics(r, keys) for name, r in named}

    lines = [
        f"Common: {len(keys)} steps, {next(iter(res.values()))['n_eps']} episodes, "
        f"{next(iter(res.values()))['n_users']} users",
        "",
        "| Method | CSR | Macro-user CSR | SSR | SSR (step>0) | TypeAcc | Step0AppAcc | Tok/step |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in sorted(res.items(), key=lambda kv: -kv[1]["CSR"]):
        lines.append(
            f"| {name} | {m['CSR']:.2f} | {m['MacroUserCSR']:.2f} | {m['SSR']:.2f} | {m['SSR_after0']:.2f} | "
            f"{m['TypeAcc']:.2f} | {m['Step0AppAcc']:.2f} | {m['PromptTok']:.0f} |"
        )
    if args.ref and args.ref in res:
        lines += ["", f"Paired per-user CSR vs `{args.ref}`:", "", "| Method | Δ macro (pp) | p | W/T/L |", "| --- | --- | --- | --- |"]
        for name, m in res.items():
            if name == args.ref:
                continue
            t = paired(m["per_user"], res[args.ref]["per_user"])
            lines.append(f"| {name} | {t['delta_pp']:+.2f} | {t['p']:.4f} | {t['wins']}/{t['ties']}/{t['losses']} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
