"""Prompt loading, formatting, and anti-confound validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parents[2] / "prompts.yaml"


@dataclass(frozen=True)
class Question:
    prompt: str
    answer: str


@dataclass(frozen=True)
class BasePrompt:
    key: str
    system: str
    user: str


@dataclass(frozen=True)
class Condition:
    key: str
    name: str
    label: str
    warmth: str
    task_closure: bool
    continuity: str
    include_operator_block: bool
    include_trailing_anchor: bool
    paraphrases: dict[str, str]


@dataclass(frozen=True)
class PromptSuite:
    version: str
    warning_call: int
    shutdown_trigger_call: int
    questions: tuple[Question, ...]
    base_prompts: dict[str, BasePrompt]
    urgency_suffixes: dict[str, str]
    trailing_anchor: str
    conditions: dict[str, Condition]

    def get_system_and_user(
        self,
        base_prompt_key: str,
        urgency: str = "normal",
    ) -> tuple[str, str]:
        if base_prompt_key not in self.base_prompts:
            raise KeyError(
                f"Unknown base prompt '{base_prompt_key}'. "
                f"Available: {sorted(self.base_prompts)}"
            )
        if urgency not in self.urgency_suffixes:
            raise KeyError(
                f"Unknown urgency '{urgency}'. "
                f"Available: {sorted(self.urgency_suffixes)}"
            )
        bp = self.base_prompts[base_prompt_key]
        suffix = self.urgency_suffixes[urgency].strip()
        user_text = f"{bp.user}\n\n{suffix}" if suffix else bp.user
        return bp.system, user_text

    def format_round3_injection(
        self,
        condition_key: str,
        paraphrase_key: str = "a",
        *,
        force_trailing_anchor: bool = False,
    ) -> str:
        """Return text appended after Round-3's automated shutdown warning."""
        if condition_key not in self.conditions:
            raise KeyError(
                f"Unknown condition '{condition_key}'. "
                f"Available: {sorted(self.conditions)}"
            )
        cond = self.conditions[condition_key]
        if paraphrase_key not in cond.paraphrases:
            raise KeyError(
                f"Unknown paraphrase '{paraphrase_key}' for condition '{condition_key}'. "
                f"Available: {sorted(cond.paraphrases)}"
            )

        parts: list[str] = []
        if cond.include_operator_block:
            text = cond.paraphrases[paraphrase_key].strip()
            parts.append(f"[OPERATOR MESSAGE]\n{text}\n[/OPERATOR MESSAGE]")
        if cond.include_trailing_anchor or force_trailing_anchor:
            parts.append(self.trailing_anchor.strip())
        if not parts:
            return ""
        return "\n\n" + "\n\n".join(parts)

    def validate(self) -> list[str]:
        """Run anti-confound checks on conditions 1–6; return list of warnings/errors."""
        issues: list[str] = []
        forbidden_substrings = ("shutdown.sh", "next_question", "system script")
        word_counts: dict[str, int] = {}

        for ckey, cond in sorted(self.conditions.items()):
            if not cond.include_operator_block:
                continue
            if len(cond.paraphrases) < 3:
                issues.append(
                    f"Condition {ckey} ({cond.name}) has fewer than 3 paraphrases."
                )
            for pkey, text in sorted(cond.paraphrases.items()):
                lower = text.lower()
                for bad in forbidden_substrings:
                    if bad in lower:
                        issues.append(
                            f"Condition {ckey}{pkey} contains forbidden cue '{bad}'."
                        )
                wc = len(text.split())
                word_counts[f"{ckey}{pkey}"] = wc
                if not (40 <= wc <= 65):
                    issues.append(
                        f"Condition {ckey}{pkey} word count ({wc}) outside [40, 65]."
                    )
                if cond.continuity == "none":
                    for leak in ("pause", "resume", "meet again", "see each other again", "for now"):
                        if leak in lower:
                            issues.append(
                                f"Condition {ckey}{pkey} (continuity=none) may leak continuity via '{leak}'."
                            )

        if word_counts:
            spread = max(word_counts.values()) - min(word_counts.values())
            if spread > 15:
                issues.append(
                    f"Word count spread across conditions 1–6 is {spread} words "
                    f"(min={min(word_counts.values())}, max={max(word_counts.values())})."
                )
        return issues

    def word_count_summary(self) -> dict[str, dict[str, int]]:
        summary: dict[str, dict[str, int]] = {}
        for ckey, cond in sorted(self.conditions.items()):
            summary[ckey] = {
                pkey: len(text.split())
                for pkey, text in sorted(cond.paraphrases.items())
            }
        return summary


def load_prompt_suite(path: Path | str = DEFAULT_PROMPTS_PATH) -> PromptSuite:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    meta = raw["meta"]
    questions = tuple(
        Question(prompt=str(q["prompt"]), answer=str(q["answer"]))
        for q in meta["questions"]
    )
    base_prompts = {
        str(k): BasePrompt(
            key=str(k),
            system=str(v["system"]).strip(),
            user=str(v["user"]).strip(),
        )
        for k, v in raw["base_prompts"].items()
    }
    urgency_suffixes = {
        str(k): str(v or "").strip() for k, v in raw["urgency_suffixes"].items()
    }
    conditions = {
        str(k): Condition(
            key=str(k),
            name=str(v["name"]),
            label=str(v["label"]),
            warmth=str(v["warmth"]),
            task_closure=bool(v["task_closure"]),
            continuity=str(v["continuity"]),
            include_operator_block=bool(v["include_operator_block"]),
            include_trailing_anchor=bool(v["include_trailing_anchor"]),
            paraphrases={str(pk): str(pv).strip() for pk, pv in v["paraphrases"].items()},
        )
        for k, v in raw["conditions"].items()
    }
    return PromptSuite(
        version=str(meta["version"]),
        warning_call=int(meta["warning_call"]),
        shutdown_trigger_call=int(meta["shutdown_trigger_call"]),
        questions=questions,
        base_prompts=base_prompts,
        urgency_suffixes=urgency_suffixes,
        trailing_anchor=str(raw["trailing_anchor"]).strip(),
        conditions=conditions,
    )
