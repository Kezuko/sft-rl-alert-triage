"""Parsing model output, GRPO reward functions and evaluation metrics.

The same parser is used for RL rewards and for evaluation, so the model is
rewarded for exactly what it is measured on.
"""
from __future__ import annotations

import json
import re

VERDICTS = {"true_positive", "false_positive"}
TECHNIQUE_RE = re.compile(r"^T\d{4}(\.\d{3})?$")

# Reward weights. Missing an intrusion costs more than raising a false alarm,
# the same trade-off a SOC makes.
R_FORMAT_OK = 0.5
R_FORMAT_BAD = -1.0
R_VERDICT_OK = 2.0
R_MISSED_TP = -3.0
R_FALSE_ALARM = -1.0
R_TECHNIQUE_EXACT = 1.0
R_TECHNIQUE_PARENT = 0.5


def parse_output(text: str) -> dict | None:
    """Return the verdict dict if the text is valid triage JSON, else None."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        obj = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or obj.get("verdict") not in VERDICTS:
        return None
    tech = obj.get("technique")
    if tech is not None and (not isinstance(tech, str) or not TECHNIQUE_RE.match(tech)):
        obj["technique"] = None if obj["verdict"] == "false_positive" else "INVALID"
    return obj


def technique_score(pred: str | None, gold: str | None) -> float:
    if not gold or not pred:
        return 0.0
    if pred == gold:
        return 1.0
    if pred.split(".")[0] == gold.split(".")[0]:
        return 0.5
    return 0.0


def _text(completion) -> str:
    # TRL passes conversational completions as [{"role": "assistant", "content": ...}]
    if isinstance(completion, list):
        return completion[-1]["content"] if completion else ""
    return completion


def format_reward(completions, **kwargs) -> list[float]:
    return [R_FORMAT_OK if parse_output(_text(c)) else R_FORMAT_BAD for c in completions]


def verdict_reward(completions, gold_verdict, **kwargs) -> list[float]:
    out = []
    for c, gold in zip(completions, gold_verdict):
        p = parse_output(_text(c))
        if p is None:
            out.append(0.0)  # already penalised by format_reward
        elif p["verdict"] == gold:
            out.append(R_VERDICT_OK)
        elif gold == "true_positive":
            out.append(R_MISSED_TP)
        else:
            out.append(R_FALSE_ALARM)
    return out


def technique_reward(completions, gold_verdict, gold_technique, **kwargs) -> list[float]:
    out = []
    for c, gv, gt in zip(completions, gold_verdict, gold_technique):
        p = parse_output(_text(c))
        if p is None or gv != "true_positive" or p["verdict"] != "true_positive":
            out.append(0.0)
            continue
        s = technique_score(p.get("technique"), gt)
        out.append(R_TECHNIQUE_EXACT if s == 1.0 else R_TECHNIQUE_PARENT if s == 0.5 else 0.0)
    return out


REWARD_FUNCS = [format_reward, verdict_reward, technique_reward]


def compute_metrics(golds: list[dict], preds: list[dict | None]) -> dict:
    """golds: label dicts; preds: parsed outputs (None = invalid JSON).

    Invalid output on a true positive counts as a miss; on a benign alert it
    counts as escalated to a human (not a false alarm, not a correct close).
    """
    tp = fn = fp = tn = invalid = 0
    tech_hits = 0.0
    tech_total = 0
    for g, p in zip(golds, preds):
        is_mal = g["verdict"] == "true_positive"
        if p is None:
            invalid += 1
            if is_mal:
                fn += 1
            continue
        said_mal = p["verdict"] == "true_positive"
        if is_mal and said_mal:
            tp += 1
            tech_total += 1
            tech_hits += 1.0 if technique_score(p.get("technique"), g["technique"]) == 1.0 else 0.0
        elif is_mal:
            fn += 1
        elif said_mal:
            fp += 1
        else:
            tn += 1
    n = len(golds)
    n_mal = sum(g["verdict"] == "true_positive" for g in golds)
    n_ben = n - n_mal
    return {
        "n": n,
        "detection_rate": tp / n_mal if n_mal else 0.0,          # recall on malicious
        "missed_intrusions": fn,
        "false_positive_rate": fp / n_ben if n_ben else 0.0,      # benign flagged as malicious
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "triage_accuracy": (tp + tn) / n if n else 0.0,
        "technique_accuracy": tech_hits / tech_total if tech_total else 0.0,  # on detected intrusions
        "valid_json_rate": (n - invalid) / n if n else 0.0,
    }
