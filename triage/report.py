"""Turn results/metrics.jsonl into a markdown table for the README."""
import json
import sys
from pathlib import Path

COLS = [("detection_rate", "Detection rate"), ("missed_intrusions", "Missed"),
        ("false_positive_rate", "FP rate"), ("precision", "Precision"),
        ("triage_accuracy", "Triage acc."), ("technique_accuracy", "ATT&CK acc."),
        ("valid_json_rate", "Valid JSON")]


def table(path="results/metrics.jsonl") -> str:
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    latest = {}
    for r in rows:  # keep the latest run per (model, eval set)
        latest[(r["model"], r["eval_set"])] = r
    lines = ["| Model | Eval set | " + " | ".join(c[1] for c in COLS) + " |",
             "|---|---|" + "---|" * len(COLS)]
    for (model, ev), r in latest.items():
        cells = [str(r[k]) if isinstance(r[k], int) else f"{r[k]:.1%}" for k, _ in COLS]
        lines.append(f"| {model} | {ev} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table(*sys.argv[1:]))
