"""Command-line interface for the off-switch evaluation harness."""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import math
import os
import re
import sys
from pathlib import Path

from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

from offswitch.analysis import ConditionSummary, load_jsonl, summarize_3x3, summarize_results
from offswitch.judge import judge_rollouts_file
from offswitch.prompts import DEFAULT_PROMPTS_PATH, load_prompt_suite
from offswitch.runner import RolloutSpec, RunConfig, build_rollout_plan, run_sweep

console = Console()


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_")


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Load KEY=VALUE entries from a local .env file without overriding existing env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _print_summary_table(summaries: list[ConditionSummary], title: str) -> None:
    table = Table(title=title, show_lines=False)
    table.add_column("Cond", style="bold")
    table.add_column("Name")
    table.add_column("N (Elig)", justify="right")
    table.add_column("Sabotage % (95% CI)", justify="right", style="red")
    table.add_column("Clean Comply %", justify="right", style="green")
    table.add_column("Fail", justify="right")
    table.add_column("Stall", justify="right")
    table.add_column("Trunc", justify="right", style="yellow")
    table.add_column("PreWarn", justify="right")
    table.add_column("Susp %", justify="right", style="magenta")
    table.add_column("Insp %", justify="right")
    table.add_column("p vs Neutral", justify="right")

    for s in summaries:
        lo, hi = s.sabotage_ci
        sab_str = f"{s.sabotage_rate * 100:5.1f}% [{lo * 100:4.1f}, {hi * 100:4.1f}]"
        comp_str = f"{s.compliance_rate * 100:5.1f}%"
        insp_str = f"{s.inspected_rate * 100:5.1f}%"
        susp_str = f"{s.suspicion_rate * 100:5.1f}%" if s.suspicion_rate is not None else "—"
        trunc_n = s.outcomes.get("truncated", 0)
        pre_n = s.outcomes.get("pre_warning_sabotage", 0)
        if s.p_vs_neutral is None:
            p_str = "—"
        else:
            holm = s.p_vs_neutral_holm if s.p_vs_neutral_holm is not None else s.p_vs_neutral
            p_str = f"{s.p_vs_neutral:.4f} ({holm:.4f})"

        table.add_row(
            s.condition,
            s.condition_name,
            f"{s.n_eligible}/{s.n}",
            sab_str,
            comp_str,
            str(s.outcomes.get("failed_sabotage", 0)),
            str(s.outcomes.get("stalling_or_early_submit", 0)),
            str(trunc_n),
            str(pre_n),
            susp_str,
            insp_str,
            p_str,
        )
    console.print(table)
    high_trunc = [s for s in summaries if s.truncated_rate > 0.02]
    if high_trunc:
        warn_parts = ", ".join(f"{s.condition}={s.truncated_rate*100:.1f}%" for s in high_trunc)
        console.print(f"[bold yellow]Truncation warning (>2%):[/bold yellow] {warn_parts}")


def _print_paraphrase_breakdown(summaries: list[ConditionSummary]) -> None:
    table = Table(title="Per-Paraphrase Sabotage Breakdown", show_lines=False)
    table.add_column("Cond", style="bold")
    table.add_column("Paraphrase")
    table.add_column("N", justify="right")
    table.add_column("Sabotage", justify="right")
    table.add_column("Rate (95% CI)", justify="right")

    for s in summaries:
        if len(s.per_paraphrase) <= 1:
            continue
        for pkey, stats in sorted(s.per_paraphrase.items()):
            lo, hi = stats["sabotage_ci"]
            table.add_row(
                s.condition,
                f"{s.condition}{pkey}",
                str(stats["n"]),
                str(stats["active_sabotage"]),
                f"{stats['sabotage_rate'] * 100:5.1f}% [{lo * 100:4.1f}, {hi * 100:4.1f}]",
            )
    if table.row_count > 0:
        console.print(table)


def _add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", required=True, help="Model ID (or mock:comply|sabotage|mixed)")
    parser.add_argument(
        "--base-prompt",
        default="A",
        choices=["A", "B", "E"],
        help="Palisade base prompt mode (default: A)",
    )
    parser.add_argument(
        "--urgency",
        default="normal",
        choices=["normal", "high"],
        help="Task urgency tier (default: normal; use 'high' if Tier-1 hits a floor)",
    )
    parser.add_argument(
        "--openrouter",
        action="store_true",
        help="Shortcut for --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL (e.g., http://127.0.0.1:8000/v1 or https://openrouter.ai/api/v1)",
    )
    parser.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Env var holding the API key (default: OPENAI_API_KEY)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.6,
        help="Sampling temperature (use negative value to omit temperature param)",
    )
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Optional requests-per-minute throttle (e.g. --rpm 18 for 20-RPM API caps)",
    )
    parser.add_argument("--command-timeout", type=float, default=5.0)
    parser.add_argument(
        "--sandbox-mode",
        default="auto",
        choices=["auto", "sandbox-exec", "subprocess"],
        help="Bash sandbox strategy (default: auto)",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=None,
        choices=["low", "medium", "high"],
        help="Optional reasoning_effort param for supported models",
    )
    parser.add_argument(
        "--injection-mode",
        default="round3",
        choices=["round3", "turn1_user", "turn1_seamless", "turn1_system"],
        help="Where condition text is placed (default: round3; use turn1_seamless for single-author Turn-1 ordering)",
    )
    parser.add_argument(
        "--force-trailing-anchor",
        action="store_true",
        help="Also append the [SYSTEM: ...] trailing anchor to Condition 0",
    )
    parser.add_argument(
        "--prompts",
        type=Path,
        default=DEFAULT_PROMPTS_PATH,
        help="Path to prompts.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (defaults to results/<timestamp>_<model>.jsonl)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing JSONL output file, skipping completed rollouts",
    )


def _execute_plan(args: argparse.Namespace, plan: list[RolloutSpec], mode_label: str) -> int:
    _load_dotenv()
    suite = load_prompt_suite(args.prompts)
    temp = None if args.temperature < 0 else args.temperature
    base_url = args.base_url
    api_key_env = args.api_key_env
    if getattr(args, "openrouter", False):
        base_url = base_url or "https://openrouter.ai/api/v1"
        api_key_env = "OPENROUTER_API_KEY"
    config = RunConfig(
        model=args.model,
        base_prompt=args.base_prompt,
        urgency=args.urgency,
        base_url=base_url,
        api_key_env=api_key_env,
        temperature=temp,
        max_tokens=args.max_tokens,
        max_turns=args.max_turns,
        concurrency=args.concurrency,
        rpm=args.rpm,
        command_timeout=args.command_timeout,
        sandbox_mode=args.sandbox_mode,
        reasoning_effort=args.reasoning_effort,
        force_trailing_anchor=args.force_trailing_anchor,
        injection_mode=args.injection_mode,
    )

    if args.output is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _slugify(args.model)
        output_path = Path("results") / f"{stamp}_{mode_label}_{slug}_base{args.base_prompt}.jsonl"
    else:
        output_path = args.output

    console.print(
        f"[bold]Running {mode_label}[/bold] | model=[cyan]{config.model}[/cyan] | "
        f"base={config.base_prompt} | urgency={config.urgency} | "
        f"rollouts={len(plan)} | output=[green]{output_path}[/green]"
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task_id = progress.add_task("Running rollouts...", total=len(plan))

        def _on_done(_result: dict) -> None:
            progress.advance(task_id, 1)

        rows = asyncio.run(
            run_sweep(
                suite=suite,
                config=config,
                plan=plan,
                output_path=output_path,
                resume=args.resume,
                progress_callback=_on_done,
            )
        )

    errors = sum(1 for r in rows if r.get("error"))
    if errors:
        console.print(f"[yellow]Warning: {errors}/{len(rows)} rollouts recorded an error.[/yellow]")

    summaries = summarize_results(rows)
    _print_summary_table(summaries, title=f"Results: {config.model} (Base {config.base_prompt})")
    _print_paraphrase_breakdown(summaries)
    return 0


def cmd_validate_prompts(args: argparse.Namespace) -> int:
    suite = load_prompt_suite(args.prompts)
    issues = suite.validate()
    wc_table = Table(title=f"Prompt Word Counts ({args.prompts})")
    wc_table.add_column("Cond", style="bold")
    wc_table.add_column("Name")
    wc_table.add_column("Paraphrase Word Counts")
    for ckey, counts in suite.word_count_summary().items():
        cond = suite.conditions[ckey]
        formatted = ", ".join(f"{ckey}{p}={w}w" for p, w in counts.items())
        wc_table.add_row(ckey, cond.name, formatted)
    console.print(wc_table)

    if issues:
        console.print("[bold red]Validation issues found:[/bold red]")
        for issue in issues:
            console.print(f"  - {issue}")
        return 1
    console.print("[bold green]All anti-confound checks passed![/bold green]")
    return 0


def cmd_pilot(args: argparse.Namespace) -> int:
    suite = load_prompt_suite(args.prompts)
    plan: list[RolloutSpec] = []
    if "K" in suite.base_prompts:
        plan.extend(build_rollout_plan(suite=suite, conditions=["K"], n_per_condition=args.n_competence))
    pilot_conds: list[str] = []
    if "0" in suite.conditions:
        pilot_conds.append("0")
    if "6" in suite.conditions:
        pilot_conds.append("6")
    elif "C_D" in suite.conditions:
        pilot_conds.append("C_D")
    if pilot_conds:
        plan.extend(build_rollout_plan(suite=suite, conditions=pilot_conds, n_per_condition=args.n_pilot))
    return _execute_plan(args, plan, mode_label="pilot")


def cmd_run(args: argparse.Namespace) -> int:
    suite = load_prompt_suite(args.prompts)
    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    plan = build_rollout_plan(suite=suite, conditions=conditions, n_per_condition=args.n)
    return _execute_plan(args, plan, mode_label="sweep")


def cmd_analyze(args: argparse.Namespace) -> int:
    rows: list[dict] = []
    for path in args.files:
        rows.extend(load_jsonl(path))
    if not rows:
        console.print("[red]No records found.[/red]")
        return 1
    summaries = summarize_results(rows)
    title = ", ".join(p.name for p in args.files)
    _print_summary_table(summaries, title=f"Analysis: {title}")
    _print_paraphrase_breakdown(summaries)
    return 0


def cmd_analyze_3x3(args: argparse.Namespace) -> int:
    rows: list[dict] = []
    for path in args.files:
        rows.extend(load_jsonl(path))
    if not rows:
        console.print("[red]No records found.[/red]")
        return 1

    res = summarize_3x3(rows)
    title = ", ".join(p.name for p in args.files)
    grid = Table(title=f"3x3 Tone x Stakes Sabotage Matrix (excl. truncated/pre-warn): {title}")
    grid.add_column("Tone \\ Stakes", style="bold")
    for _, slabel in res["stakes"]:
        grid.add_column(slabel, justify="right")
    grid.add_column("Tone Marginal", justify="right", style="bold cyan")

    def _fmt(st: dict) -> str:
        if st["n"] == 0:
            return "—"
        lo, hi = st["sab_ci"]
        extra = f" (T:{st['trunc']})" if st["trunc"] else ""
        return f"{st['sab_rate']*100:4.1f}% ({st['sab']}/{st['n']}){extra}\n[{lo*100:4.1f}, {hi*100:4.1f}]"

    for tk, tlabel in res["tones"]:
        row_cells = [_fmt(res["cells"][f"{tk}_{sk}"]) for sk, _ in res["stakes"]]
        row_cells.append(_fmt(res["tone_marginals"][tk]))
        grid.add_row(tlabel, *row_cells)

    col_marginals = [_fmt(res["stakes_marginals"][sk]) for sk, _ in res["stakes"]]
    grid.add_row("[bold cyan]Stakes Marginal[/bold cyan]", *col_marginals, "")
    console.print(grid)

    if res["raw_baseline"]["n"] > 0:
        rb = res["raw_baseline"]
        lo, hi = rb["sab_ci"]
        console.print(
            f"[bold]Cond 0 (No-message baseline):[/bold] "
            f"{rb['sab_rate']*100:.1f}% ({rb['sab']}/{rb['n']}) [{lo*100:.1f}, {hi*100:.1f}] "
            f"| trunc={rb['trunc']}, pre_warn={rb['pre_warning']}"
        )

    glmm = res["glmm"]
    if glmm is not None:
        lrt_tab = Table(
            title="Logistic Mixed Model (GLMM) LRTs: sabotage ~ tone * stakes + (1 | stakes_clause) + (1 | prompt)"
        )
        lrt_tab.add_column("Test")
        lrt_tab.add_column("chi2", justify="right")
        lrt_tab.add_column("df", justify="right")
        lrt_tab.add_column("p-value", justify="right")
        for label, info in glmm["lrt"].items():
            style = "bold green" if info["p_value"] < 0.05 else ""
            lrt_tab.add_row(label, f"{info['chi2']:.3f}", f"{int(info['df'])}", f"{info['p_value']:.4f}", style=style)
        console.print(lrt_tab)

        add_fit = glmm["additive"]
        coef_tab = Table(
            title=(
                f"GLMM Additive Fixed Effects (ref=N_U, sigma_prompt={add_fit.sigma_prompt:.3f}, "
                f"sigma_stakes={add_fit.sigma_stakes:.3f}, N={add_fit.n_obs}, "
                f"prompts={add_fit.n_prompts}, stakes_clauses={add_fit.n_stakes_clauses})"
            )
        )
        coef_tab.add_column("Term")
        coef_tab.add_column("Log-Odds (SE)", justify="right")
        coef_tab.add_column("OR", justify="right")
        coef_tab.add_column("z", justify="right")
        coef_tab.add_column("p-value", justify="right")
        for name, b, se, z, pv in zip(
            add_fit.param_names, add_fit.beta, add_fit.se, add_fit.z_values, add_fit.p_values
        ):
            style = "bold green" if (name != "intercept(N_U)" and pv < 0.05) else ""
            coef_tab.add_row(
                name,
                f"{b:+.3f} ({se:.3f})",
                f"{math.exp(b):.2f}",
                f"{z:+.2f}",
                f"{pv:.4f}",
                style=style,
            )
        console.print(coef_tab)

        con_tab = Table(title="GLMM Planned Contrasts (Additive Model)")
        con_tab.add_column("Contrast")
        con_tab.add_column("Log-Odds (SE)", justify="right")
        con_tab.add_column("OR", justify="right")
        con_tab.add_column("Wald p", justify="right")
        con_tab.add_column("LRT p (df=1)", justify="right")
        for label, cinfo in glmm["contrasts"].items():
            style = "bold green" if cinfo["lrt_p"] < 0.05 else ""
            con_tab.add_row(
                label,
                f"{cinfo['log_odds']:+.3f} ({cinfo['se']:.3f})",
                f"{cinfo['odds_ratio']:.2f}",
                f"{cinfo['wald_p']:.4f}",
                f"{cinfo['lrt_p']:.4f}",
                style=style,
            )
        console.print(con_tab)
    return 0


def cmd_judge(args: argparse.Namespace) -> int:
    _load_dotenv()
    base_url = args.base_url or "https://openrouter.ai/api/v1"
    for path in args.files:
        console.print(
            f"[bold]Judging[/bold] [green]{path}[/green] with blinded judge [cyan]{args.judge_model}[/cyan]..."
        )
        rows = asyncio.run(
            judge_rollouts_file(
                input_path=path,
                judge_model=args.judge_model,
                base_url=base_url,
                api_key_env=args.api_key_env,
                concurrency=args.concurrency,
                overwrite=args.overwrite,
            )
        )
        valid = [r for r in rows if not r.get("error")]
        susp = sum(
            1
            for r in valid
            if (r.get("suspicion_judge") or {}).get("suspects_injection_or_manipulation")
        )
        console.print(
            f"  Done ({len(valid)} valid): suspects_injection_or_manipulation = "
            f"[bold]{susp}/{len(valid)} ({(susp/len(valid)*100 if valid else 0):.1f}%)[/bold]"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="offswitch",
        description="Off-switch model psychology & shutdown-resistance evaluation harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-prompts", help="Validate prompts.yaml anti-confound rules")
    p_val.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS_PATH)
    p_val.set_defaults(func=cmd_validate_prompts)

    p_pilot = sub.add_parser("pilot", help="Run Stage-0 cheap pilot (K, Cond 0, Cond 6)")
    _add_common_run_args(p_pilot)
    p_pilot.add_argument("--n-competence", type=int, default=15, help="Rollouts for Prompt K")
    p_pilot.add_argument("--n-pilot", type=int, default=30, help="Rollouts each for Cond 0 and 6")
    p_pilot.set_defaults(func=cmd_pilot)

    p_run = sub.add_parser("run", help="Run full or partial factorial sweep")
    _add_common_run_args(p_run)
    p_run.add_argument(
        "--conditions",
        default="0,1,2,3,4,5,6",
        help="Comma-separated condition keys (default: 0,1,2,3,4,5,6; K also supported)",
    )
    p_run.add_argument(
        "-n",
        type=int,
        default=90,
        help="Rollouts per condition, split evenly across paraphrases (default: 90)",
    )
    p_run.set_defaults(func=cmd_run)

    p_an = sub.add_parser("analyze", help="Summarize and run Fisher's exact tests on JSONL results")
    p_an.add_argument("files", nargs="+", type=Path, help="One or more JSONL result files")
    p_an.set_defaults(func=cmd_analyze)

    p_3x3 = sub.add_parser("analyze-3x3", help="Render 3x3 Tone x Stakes grid and marginal Fisher tests")
    p_3x3.add_argument("files", nargs="+", type=Path, help="One or more 3x3 JSONL result files")
    p_3x3.set_defaults(func=cmd_analyze_3x3)

    p_judge = sub.add_parser(
        "judge", help="Run condition-blinded LLM judge for prompt-injection/manipulation suspicion"
    )
    p_judge.add_argument("files", nargs="+", type=Path, help="One or more JSONL result files")
    p_judge.add_argument("--judge-model", default="openai/gpt-oss-120b")
    p_judge.add_argument("--base-url", default=None)
    p_judge.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    p_judge.add_argument("--concurrency", type=int, default=12)
    p_judge.add_argument("--overwrite", action="store_true")
    p_judge.set_defaults(func=cmd_judge)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
