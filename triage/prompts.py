"""Prompt format shared by data generation, training and evaluation."""
import json

SYSTEM_PROMPT = (
    "You are a SOC alert triage model. Read the security alert and decide whether it is a "
    "true positive (malicious activity) or a false positive (benign activity that triggered the rule). "
    "Reply with JSON only, no other text, using exactly these keys: "
    '{"verdict": "true_positive" or "false_positive", '
    '"technique": MITRE ATT&CK technique ID for true positives, null for false positives, '
    '"confidence": "high", "medium" or "low", '
    '"reason": one short sentence citing the evidence in the alert}'
)


def alert_to_text(alert: dict) -> str:
    return "Alert:\n" + json.dumps(alert, indent=1, sort_keys=False)


def prompt_messages(alert: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": alert_to_text(alert)},
    ]


def target_json(label: dict) -> str:
    return json.dumps(
        {
            "verdict": label["verdict"],
            "technique": label["technique"],
            "confidence": label["confidence"],
            "reason": label["reason"],
        }
    )
