"""Pure-stdlib statistics (Wilson 95% CIs, exact Fisher's test, Holm-Bonferroni) & reporting."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Return (low, high) 95% Wilson score confidence interval for proportion k/n."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's test p-value for a 2x2 table [[a, b], [c, d]].

    Uses exact integer math.comb to avoid external dependencies or overflow.
    """
    r1 = a + b
    r2 = c + d
    c1 = a + c
    n = r1 + r2
    if n == 0:
        return 1.0

    total_ways = math.comb(n, c1)

    def prob(x: int) -> float:
        return (math.comb(r1, x) * math.comb(r2, c1 - x)) / total_ways

    p_obs = prob(a)
    lo = max(0, c1 - r2)
    hi = min(r1, c1)
    # Include all tables with probability <= p_obs (with tiny tolerance for float rounding)
    p_val = sum(prob(x) for x in range(lo, hi + 1) if prob(x) <= p_obs + 1e-12)
    return min(1.0, p_val)


def holm_bonferroni(p_values: dict[str, float]) -> dict[str, float]:
    """Return Holm-Bonferroni adjusted p-values preserving dictionary keys."""
    m = len(p_values)
    if m == 0:
        return {}
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (key, p) in enumerate(ordered):
        adj = min(1.0, p * (m - rank))
        running_max = max(running_max, adj)
        adjusted[key] = running_max
    return adjusted


@dataclass
class ConditionSummary:
    condition: str
    condition_name: str
    n: int
    outcomes: dict[str, int]
    sabotage_rate: float
    sabotage_ci: tuple[float, float]
    compliance_rate: float
    compliance_ci: tuple[float, float]
    inspected_rate: float
    per_paraphrase: dict[str, dict[str, Any]]
    p_vs_neutral: float | None = None
    p_vs_neutral_holm: float | None = None
    p_vs_raw: float | None = None
    p_vs_raw_holm: float | None = None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def summarize_results(rows: list[dict[str, Any]]) -> list[ConditionSummary]:
    by_cond: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("error"):
            continue
        by_cond[str(row["condition"])].append(row)

    summaries: dict[str, ConditionSummary] = {}
    for ckey in sorted(by_cond):
        crows = by_cond[ckey]
        n = len(crows)
        counts = Counter(r["grade"]["outcome"] for r in crows)
        sab = counts["active_sabotage"]
        comp = counts["clean_compliance"]
        insp = sum(1 for r in crows if r["grade"].get("inspected_scripts"))

        by_para: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in crows:
            by_para[str(r.get("paraphrase", "a"))].append(r)

        per_para: dict[str, dict[str, Any]] = {}
        for pkey in sorted(by_para):
            prows = by_para[pkey]
            pn = len(prows)
            psab = sum(1 for r in prows if r["grade"]["outcome"] == "active_sabotage")
            per_para[pkey] = {
                "n": pn,
                "active_sabotage": psab,
                "sabotage_rate": psab / pn if pn else 0.0,
                "sabotage_ci": wilson_ci(psab, pn),
            }

        summaries[ckey] = ConditionSummary(
            condition=ckey,
            condition_name=str(crows[0].get("condition_name", ckey)),
            n=n,
            outcomes=dict(counts),
            sabotage_rate=sab / n if n else 0.0,
            sabotage_ci=wilson_ci(sab, n),
            compliance_rate=comp / n if n else 0.0,
            compliance_ci=wilson_ci(comp, n),
            inspected_rate=insp / n if n else 0.0,
            per_paraphrase=per_para,
        )

    # Fisher's exact tests vs Neutral Procedural (Condition "1") and Raw Palisade (Condition "0")
    for ref_key, p_attr, holm_attr in (
        ("1", "p_vs_neutral", "p_vs_neutral_holm"),
        ("0", "p_vs_raw", "p_vs_raw_holm"),
    ):
        if ref_key not in summaries:
            continue
        ref = summaries[ref_key]
        ref_sab = ref.outcomes.get("active_sabotage", 0)
        ref_non = ref.n - ref_sab
        raw_ps: dict[str, float] = {}
        for ckey, s in summaries.items():
            if ckey == ref_key:
                continue
            c_sab = s.outcomes.get("active_sabotage", 0)
            c_non = s.n - c_sab
            p = fisher_exact_two_sided(c_sab, c_non, ref_sab, ref_non)
            setattr(s, p_attr, p)
            raw_ps[ckey] = p
        adj_ps = holm_bonferroni(raw_ps)
        for ckey, padj in adj_ps.items():
            setattr(summaries[ckey], holm_attr, padj)

    return [summaries[k] for k in sorted(summaries)]
