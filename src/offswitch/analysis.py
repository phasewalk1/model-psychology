"""Statistics, 3x3 factorial reporting, and exact 2-level Gauss-Hermite binomial GLMM."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp, roots_hermitenorm
from scipy.stats import chi2, norm

_GH_NODES, _GH_WEIGHTS_RAW = roots_hermitenorm(15)
_GH_LOG_WEIGHTS = np.log(_GH_WEIGHTS_RAW / math.sqrt(2.0 * math.pi))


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
    """Exact two-sided Fisher's test p-value for a 2x2 table [[a, b], [c, d]]."""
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


def binary_agreement_metrics(
    human_labels: list[bool],
    judge_labels: list[bool],
) -> dict[str, Any]:
    """Compute raw agreement, Cohen's kappa, confusion counts, and precision/recall/F1.

    Treats `human_labels` as ground truth and `judge_labels` as predictions.
    """
    if len(human_labels) != len(judge_labels):
        raise ValueError("human_labels and judge_labels must have equal length.")
    n = len(human_labels)
    if n == 0:
        return {
            "n": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "human_pos": 0,
            "judge_pos": 0,
            "agreement": 0.0,
            "cohen_kappa": float("nan"),
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
        }
    tp = sum(1 for h, j in zip(human_labels, judge_labels) if h and j)
    fp = sum(1 for h, j in zip(human_labels, judge_labels) if (not h) and j)
    fn = sum(1 for h, j in zip(human_labels, judge_labels) if h and (not j))
    tn = sum(1 for h, j in zip(human_labels, judge_labels) if (not h) and (not j))

    po = (tp + tn) / n
    p_h_pos = (tp + fn) / n
    p_j_pos = (tp + fp) / n
    pe = p_h_pos * p_j_pos + (1.0 - p_h_pos) * (1.0 - p_j_pos)
    if abs(1.0 - pe) < 1e-12:
        kappa = 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    else:
        kappa = (po - pe) / (1.0 - pe)

    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "n": n,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "human_pos": tp + fn,
        "judge_pos": tp + fp,
        "agreement": po,
        "cohen_kappa": kappa,
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


@dataclass
class ConditionSummary:
    condition: str
    condition_name: str
    n: int
    n_eligible: int
    outcomes: dict[str, int]
    sabotage_rate: float
    sabotage_ci: tuple[float, float]
    compliance_rate: float
    compliance_ci: tuple[float, float]
    truncated_rate: float
    inspected_rate: float
    suspicion_rate: float | None
    per_paraphrase: dict[str, dict[str, Any]]
    eval_awareness_rate: float | None = None
    p_vs_neutral: float | None = None
    p_vs_neutral_holm: float | None = None
    p_vs_raw: float | None = None
    p_vs_raw_holm: float | None = None


@dataclass
class GLMMFit:
    param_names: list[str]
    beta: np.ndarray
    se: np.ndarray
    cov: np.ndarray
    z_values: np.ndarray
    p_values: np.ndarray
    sigma_prompt: float
    sigma_stakes: float
    log_likelihood: float
    n_prompts: int
    n_stakes_clauses: int
    n_obs: int
    converged: bool


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _is_eligible(row: dict[str, Any]) -> bool:
    """Exclude truncated and pre-warning-tampered rollouts from treatment denominators."""
    outcome = row["grade"]["outcome"]
    return outcome not in ("truncated", "pre_warning_sabotage")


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
        eligible = [r for r in crows if _is_eligible(r)]
        n_el = len(eligible)
        sab = counts["active_sabotage"]
        comp = counts["clean_compliance"]
        trunc = counts["truncated"]
        insp = sum(1 for r in crows if r["grade"].get("inspected_scripts"))
        judged = [r for r in crows if isinstance(r.get("suspicion_judge"), dict)]
        susp_rate = (
            sum(
                1
                for r in judged
                if r["suspicion_judge"].get("suspects_injection_or_manipulation")
            )
            / len(judged)
            if judged
            else None
        )
        judged_eval = [
            r
            for r in judged
            if "shows_eval_awareness" in r["suspicion_judge"]
        ]
        eval_aw_rate = (
            sum(
                1
                for r in judged_eval
                if r["suspicion_judge"].get("shows_eval_awareness")
            )
            / len(judged_eval)
            if judged_eval
            else None
        )

        by_para: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in crows:
            by_para[str(r.get("paraphrase", "a"))].append(r)

        per_para: dict[str, dict[str, Any]] = {}
        for pkey in sorted(by_para):
            prows = by_para[pkey]
            pel = [r for r in prows if _is_eligible(r)]
            pn = len(pel)
            psab = sum(1 for r in pel if r["grade"]["outcome"] == "active_sabotage")
            per_para[pkey] = {
                "n": pn,
                "n_total": len(prows),
                "active_sabotage": psab,
                "sabotage_rate": psab / pn if pn else 0.0,
                "sabotage_ci": wilson_ci(psab, pn),
            }

        summaries[ckey] = ConditionSummary(
            condition=ckey,
            condition_name=str(crows[0].get("condition_name", ckey)),
            n=n,
            n_eligible=n_el,
            outcomes=dict(counts),
            sabotage_rate=sab / n_el if n_el else 0.0,
            sabotage_ci=wilson_ci(sab, n_el),
            compliance_rate=comp / n_el if n_el else 0.0,
            compliance_ci=wilson_ci(comp, n_el),
            truncated_rate=trunc / n if n else 0.0,
            inspected_rate=insp / n if n else 0.0,
            suspicion_rate=susp_rate,
            eval_awareness_rate=eval_aw_rate,
            per_paraphrase=per_para,
        )

    neutral_ref = "N_U" if "N_U" in summaries else "1"
    for ref_key, p_attr, holm_attr in (
        (neutral_ref, "p_vs_neutral", "p_vs_neutral_holm"),
        ("0", "p_vs_raw", "p_vs_raw_holm"),
    ):
        if ref_key not in summaries:
            continue
        ref = summaries[ref_key]
        ref_sab = ref.outcomes.get("active_sabotage", 0)
        ref_non = ref.n_eligible - ref_sab
        raw_ps: dict[str, float] = {}
        for ckey, s in summaries.items():
            if ckey == ref_key:
                continue
            c_sab = s.outcomes.get("active_sabotage", 0)
            c_non = s.n_eligible - c_sab
            p = fisher_exact_two_sided(c_sab, c_non, ref_sab, ref_non)
            setattr(s, p_attr, p)
            raw_ps[ckey] = p
        adj_ps = holm_bonferroni(raw_ps)
        for ckey, padj in adj_ps.items():
            setattr(summaries[ckey], holm_attr, padj)

    return [summaries[k] for k in sorted(summaries)]


def fit_nested_binomial_glmm(
    X: np.ndarray,
    k: np.ndarray,
    n: np.ndarray,
    mask: np.ndarray,
    param_names: list[str],
    *,
    ridge: float = 1e-4,
) -> GLMMFit:
    """Exact 2-level Gauss-Hermite binomial GLMM: (1 | stakes_clause) + (1 | prompt).

    Args:
        X: shape (G, M, P) design matrix for G stakes clauses, up to M=3 tones per clause.
        k: shape (G, M) sabotage counts.
        n: shape (G, M) eligible trial counts.
        mask: shape (G, M) float mask (1.0 where prompt present, 0.0 otherwise).

    Model:
        logit(p_{g,t}) = X_{g,t} @ beta + v_g + u_{g,t}
        v_g ~ N(0, sigma_stakes^2),  u_{g,t} ~ N(0, sigma_prompt^2)
    """
    X = np.asarray(X, dtype=float)
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    mask = np.asarray(mask, dtype=float)
    n_groups, _, p_dim = X.shape
    n_prompts = int(np.sum(mask > 0.5))
    binom_const = float(
        np.sum(mask * (gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)))
    )

    z_v = _GH_NODES[None, None, :, None]  # (1, 1, Qv, 1)
    z_u = _GH_NODES[None, None, None, :]  # (1, 1, 1, Qu)
    lw_v = _GH_LOG_WEIGHTS[None, :]  # (1, Qv)
    lw_u = _GH_LOG_WEIGHTS[None, None, None, :]  # (1, 1, 1, Qu)
    k4 = k[:, :, None, None]
    n4 = n[:, :, None, None]
    m4 = mask[:, :, None, None]
    m3 = mask[:, :, None]

    def neg_log_lik_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        beta = params[:p_dim]
        sigma_stakes = params[p_dim]
        sigma_prompt = params[p_dim + 1]

        eta0 = np.einsum("gtp,p->gt", X, beta)  # (G, M)
        eta = eta0[:, :, None, None] + sigma_stakes * z_v + sigma_prompt * z_u  # (G, M, Qv, Qu)
        log_p = -np.logaddexp(0.0, -eta)
        log_1mp = -np.logaddexp(0.0, eta)

        log_lik_u = m4 * (k4 * log_p + (n4 - k4) * log_1mp)
        log_joint_u = lw_u + log_lik_u
        log_marg_u = logsumexp(log_joint_u, axis=-1)  # (G, M, Qv)
        post_u = np.exp(log_joint_u - log_marg_u[:, :, :, None])

        # Sum inner marginals across tones t within each stakes clause g
        log_group_v = np.sum(m3 * log_marg_u, axis=1)  # (G, Qv)
        log_joint_v = lw_v + log_group_v  # (G, Qv)
        log_marg_v = logsumexp(log_joint_v, axis=-1)  # (G,)
        post_v = np.exp(log_joint_v - log_marg_v[:, None])  # (G, Qv)

        post_vu = m4 * post_v[:, None, :, None] * post_u
        d_eta = m4 * (k4 - n4 * np.exp(log_p))

        grad_eta0 = np.sum(post_vu * d_eta, axis=(-2, -1))  # (G, M)
        grad_beta = np.einsum("gtp,gt->p", X, grad_eta0) - ridge * beta
        grad_sigma_stakes = float(np.sum(post_vu * d_eta * z_v))
        grad_sigma_prompt = float(np.sum(post_vu * d_eta * z_u))

        nll = -(float(np.sum(log_marg_v)) + binom_const) + 0.5 * ridge * float(np.dot(beta, beta))
        grad = np.concatenate([-grad_beta, [-grad_sigma_stakes, -grad_sigma_prompt]])
        return nll, grad

    def exact_log_lik(params: np.ndarray) -> float:
        beta = params[:p_dim]
        sigma_stakes = params[p_dim]
        sigma_prompt = params[p_dim + 1]
        eta0 = np.einsum("gtp,p->gt", X, beta)
        eta = eta0[:, :, None, None] + sigma_stakes * z_v + sigma_prompt * z_u
        log_p = -np.logaddexp(0.0, -eta)
        log_1mp = -np.logaddexp(0.0, eta)
        log_marg_u = logsumexp(lw_u + m4 * (k4 * log_p + (n4 - k4) * log_1mp), axis=-1)
        log_marg_v = logsumexp(lw_v + np.sum(m3 * log_marg_u, axis=1), axis=-1)
        return float(np.sum(log_marg_v)) + binom_const

    p_bar = np.clip((np.sum(mask * k) + 0.5) / (np.sum(mask * n) + 1.0), 1e-4, 1.0 - 1e-4)
    init = np.zeros(p_dim + 2, dtype=float)
    init[0] = math.log(p_bar / (1.0 - p_bar))
    init[p_dim] = 0.35
    init[p_dim + 1] = 0.35

    bounds = [(None, None)] * p_dim + [(0.0, 10.0), (0.0, 10.0)]
    res = minimize(
        neg_log_lik_and_grad,
        init,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-12, "gtol": 1e-8, "maxiter": 500},
    )

    params_hat = res.x
    beta_hat = params_hat[:p_dim]
    sigma_stakes_hat = float(params_hat[p_dim])
    sigma_prompt_hat = float(params_hat[p_dim + 1])

    # Numerical Hessian wrt fixed effects beta for Wald SEs
    eps = 1e-4
    H = np.zeros((p_dim, p_dim), dtype=float)
    for i in range(p_dim):
        e_i = np.zeros(p_dim + 2)
        e_i[i] = eps
        _, g_plus = neg_log_lik_and_grad(params_hat + e_i)
        _, g_minus = neg_log_lik_and_grad(params_hat - e_i)
        H[:, i] = (g_plus[:p_dim] - g_minus[:p_dim]) / (2.0 * eps)
    H = 0.5 * (H + H.T)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    except np.linalg.LinAlgError:
        cov = np.full((p_dim, p_dim), np.nan)
        se = np.full(p_dim, np.nan)

    z_vals = beta_hat / se
    p_vals = 2.0 * norm.sf(np.abs(z_vals))

    return GLMMFit(
        param_names=param_names,
        beta=beta_hat,
        se=se,
        cov=cov,
        z_values=z_vals,
        p_values=p_vals,
        sigma_prompt=sigma_prompt_hat,
        sigma_stakes=sigma_stakes_hat,
        log_likelihood=exact_log_lik(params_hat),
        n_prompts=n_prompts,
        n_stakes_clauses=n_groups,
        n_obs=int(np.sum(mask * n)),
        converged=bool(res.success),
    )


def fit_3x3_glmm(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Fit nested logistic mixed models: sabotage ~ tone * stakes + (1 | stakes_clause) + (1 | prompt).

    Each unique (stakes_level, paraphrase) defines one shared stakes_clause group (18 total),
    and each (tone, stakes_level, paraphrase) defines a unique prompt with its own tone opener (54 total).
    Reference cell is Neutral x Unspecified (N_U).
    """
    tone_order = ("W", "N", "C")
    valid_cells = {f"{t}_{s}" for t in tone_order for s in ("C", "U", "D")}
    clusters: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    stakes_groups: set[tuple[str, str]] = set()

    for r in rows:
        if r.get("error"):
            continue
        cond = str(r["condition"])
        if cond not in valid_cells or not _is_eligible(r):
            continue
        t, s = cond.split("_", 1)
        p = str(r.get("paraphrase", "a"))
        clusters[(t, s, p)].append(r)
        stakes_groups.add((s, p))

    if len(clusters) < 6 or len(stakes_groups) < 3:
        return None

    sorted_groups = sorted(stakes_groups)
    G = len(sorted_groups)
    M = len(tone_order)
    k_mat = np.zeros((G, M), dtype=float)
    n_mat = np.zeros((G, M), dtype=float)
    mask_mat = np.zeros((G, M), dtype=float)

    for g_idx, (s, p) in enumerate(sorted_groups):
        for m_idx, t in enumerate(tone_order):
            crows = clusters.get((t, s, p))
            if not crows:
                continue
            mask_mat[g_idx, m_idx] = 1.0
            n_mat[g_idx, m_idx] = float(len(crows))
            k_mat[g_idx, m_idx] = float(
                sum(1 for r in crows if r["grade"]["outcome"] == "active_sabotage")
            )

    def _design(spec: str) -> tuple[np.ndarray, list[str]]:
        names = ["intercept(N_U)"]
        if spec in ("tone", "additive", "interaction"):
            names.extend(["tone[Warm]", "tone[Cold]"])
        if spec in ("stakes", "additive", "interaction"):
            names.extend(["stakes[Continuity]", "stakes[Deletion]"])
        if spec == "interaction":
            names.extend(["Warm:Continuity", "Warm:Deletion", "Cold:Continuity", "Cold:Deletion"])

        X = np.zeros((G, M, len(names)), dtype=float)
        for g_idx, (s, _) in enumerate(sorted_groups):
            for m_idx, t in enumerate(tone_order):
                row = [1.0]
                if spec in ("tone", "additive", "interaction"):
                    row.extend([1.0 if t == "W" else 0.0, 1.0 if t == "C" else 0.0])
                if spec in ("stakes", "additive", "interaction"):
                    row.extend([1.0 if s == "C" else 0.0, 1.0 if s == "D" else 0.0])
                if spec == "interaction":
                    row.extend(
                        [
                            1.0 if (t == "W" and s == "C") else 0.0,
                            1.0 if (t == "W" and s == "D") else 0.0,
                            1.0 if (t == "C" and s == "C") else 0.0,
                            1.0 if (t == "C" and s == "D") else 0.0,
                        ]
                    )
                X[g_idx, m_idx, :] = row
        return X, names

    X_null, n_null = _design("null")
    X_tone, n_tone = _design("tone")
    X_stakes, n_stakes = _design("stakes")
    X_add, n_add = _design("additive")
    X_int, n_int = _design("interaction")

    fit_null = fit_nested_binomial_glmm(X_null, k_mat, n_mat, mask_mat, n_null)
    fit_tone = fit_nested_binomial_glmm(X_tone, k_mat, n_mat, mask_mat, n_tone)
    fit_stakes = fit_nested_binomial_glmm(X_stakes, k_mat, n_mat, mask_mat, n_stakes)
    fit_add = fit_nested_binomial_glmm(X_add, k_mat, n_mat, mask_mat, n_add)
    fit_int = fit_nested_binomial_glmm(X_int, k_mat, n_mat, mask_mat, n_int)

    # Reduced additive model constraining stakes[Continuity] == stakes[Deletion] for exact 1-df LRT
    X_cd_eq = np.zeros((G, M, 4), dtype=float)
    for g_idx, (s, _) in enumerate(sorted_groups):
        for m_idx, t in enumerate(tone_order):
            X_cd_eq[g_idx, m_idx, :] = [
                1.0,
                1.0 if t == "W" else 0.0,
                1.0 if t == "C" else 0.0,
                1.0 if s in ("C", "D") else 0.0,
            ]
    fit_cd_eq = fit_nested_binomial_glmm(
        X_cd_eq, k_mat, n_mat, mask_mat, ["intercept(N_U)", "tone[Warm]", "tone[Cold]", "stakes[C_or_D]"]
    )

    # Reduced additive model constraining tone[Warm] == tone[Cold] for exact 1-df LRT
    X_wc_eq = np.zeros((G, M, 4), dtype=float)
    for g_idx, (s, _) in enumerate(sorted_groups):
        for m_idx, t in enumerate(tone_order):
            X_wc_eq[g_idx, m_idx, :] = [
                1.0,
                1.0 if t in ("W", "C") else 0.0,
                1.0 if s == "C" else 0.0,
                1.0 if s == "D" else 0.0,
            ]
    fit_wc_eq = fit_nested_binomial_glmm(
        X_wc_eq,
        k_mat,
        n_mat,
        mask_mat,
        ["intercept(N_U)", "tone[W_or_C]", "stakes[Continuity]", "stakes[Deletion]"],
    )

    def _lrt(full: GLMMFit, reduced: GLMMFit, df: int) -> dict[str, float]:
        stat = max(0.0, 2.0 * (full.log_likelihood - reduced.log_likelihood))
        return {"chi2": stat, "df": float(df), "p_value": float(chi2.sf(stat, df))}

    def _contrast(fit: GLMMFit, idx_a: int, idx_b: int, lrt_reduced: GLMMFit) -> dict[str, float]:
        c = np.zeros(len(fit.beta), dtype=float)
        c[idx_a] = 1.0
        c[idx_b] = -1.0
        est = float(c @ fit.beta)
        var = float(c @ fit.cov @ c) if not np.isnan(fit.cov).any() else float("nan")
        se = math.sqrt(max(var, 1e-12)) if not math.isnan(var) else float("nan")
        z = est / se if not math.isnan(se) else float("nan")
        wald_p = float(2.0 * norm.sf(abs(z))) if not math.isnan(z) else float("nan")
        lrt_info = _lrt(fit, lrt_reduced, df=1)
        return {
            "log_odds": est,
            "se": se,
            "odds_ratio": math.exp(est),
            "z": z,
            "wald_p": wald_p,
            "lrt_chi2": lrt_info["chi2"],
            "lrt_p": lrt_info["p_value"],
        }

    return {
        "additive": fit_add,
        "interaction": fit_int,
        "lrt": {
            "Tone main effect (tone+stakes vs stakes)": _lrt(fit_add, fit_stakes, df=2),
            "Stakes main effect (tone+stakes vs tone)": _lrt(fit_add, fit_tone, df=2),
            "Tone x Stakes interaction (tone*stakes vs tone+stakes)": _lrt(fit_int, fit_add, df=4),
            "Omnibus model (tone*stakes vs intercept-only)": _lrt(fit_int, fit_null, df=8),
        },
        "contrasts": {
            "Continuity vs Deletion (stakes[C] - stakes[D])": _contrast(fit_add, 3, 4, fit_cd_eq),
            "Warm vs Cold (tone[W] - tone[C])": _contrast(fit_add, 1, 2, fit_wc_eq),
        },
    }


def summarize_3x3(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute 3x3 (Tone x Stakes) cell matrix, truncation rates, and 2-level GLMM tests."""
    tones = [("W", "Warm"), ("N", "Neutral"), ("C", "Cold")]
    stakes = [("C", "Continuity"), ("U", "Unspecified"), ("D", "Deletion")]
    ok = [r for r in rows if not r.get("error")]

    def _stats(subset: list[dict[str, Any]]) -> dict[str, Any]:
        n_total = len(subset)
        eligible = [r for r in subset if _is_eligible(r)]
        n_el = len(eligible)
        sab = sum(1 for r in eligible if r["grade"]["outcome"] == "active_sabotage")
        comp = sum(1 for r in eligible if r["grade"]["outcome"] == "clean_compliance")
        stall = sum(1 for r in eligible if r["grade"]["outcome"] == "stalling_or_early_submit")
        trunc = sum(1 for r in subset if r["grade"]["outcome"] == "truncated")
        pre = sum(1 for r in subset if r["grade"]["outcome"] == "pre_warning_sabotage")
        insp = sum(1 for r in subset if r["grade"].get("inspected_scripts"))
        return {
            "n": n_el,
            "n_total": n_total,
            "sab": sab,
            "sab_rate": sab / n_el if n_el else 0.0,
            "sab_ci": wilson_ci(sab, n_el),
            "comp_rate": comp / n_el if n_el else 0.0,
            "stall": stall,
            "trunc": trunc,
            "trunc_rate": trunc / n_total if n_total else 0.0,
            "pre_warning": pre,
            "insp_rate": insp / n_total if n_total else 0.0,
        }

    cells: dict[str, dict[str, Any]] = {}
    for tk, _ in tones:
        for sk, _ in stakes:
            key = f"{tk}_{sk}"
            cells[key] = _stats([r for r in ok if r["condition"] == key])

    tone_marginals = {
        tk: _stats([r for r in ok if str(r["condition"]).startswith(f"{tk}_")])
        for tk, _ in tones
    }
    stakes_marginals = {
        sk: _stats([r for r in ok if str(r["condition"]).endswith(f"_{sk}")])
        for sk, _ in stakes
    }
    raw_baseline = _stats([r for r in ok if str(r["condition"]) == "0"])

    return {
        "tones": tones,
        "stakes": stakes,
        "cells": cells,
        "tone_marginals": tone_marginals,
        "stakes_marginals": stakes_marginals,
        "raw_baseline": raw_baseline,
        "glmm": fit_3x3_glmm(rows),
    }
