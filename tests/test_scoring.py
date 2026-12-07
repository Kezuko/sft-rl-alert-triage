import json

from triage.scoring import (R_FALSE_ALARM, R_MISSED_TP, compute_metrics, format_reward, parse_output,
                            technique_reward, verdict_reward)

TP = json.dumps({"verdict": "true_positive", "technique": "T1003.001", "confidence": "high", "reason": "x"})
FP = json.dumps({"verdict": "false_positive", "technique": None, "confidence": "high", "reason": "x"})


def conv(text):
    return [{"role": "assistant", "content": text}]


def test_parse_valid_and_fenced():
    assert parse_output(TP)["verdict"] == "true_positive"
    assert parse_output("```json\n" + FP + "\n```")["verdict"] == "false_positive"
    assert parse_output("Sure! " + TP)["technique"] == "T1003.001"


def test_parse_rejects_bad_output():
    assert parse_output("this is malicious") is None
    assert parse_output('{"verdict": "maybe"}') is None
    assert parse_output('{"verdict": "true_positive", "technique": "credential dumping"}')["technique"] == "INVALID"


def test_missing_an_intrusion_costs_more_than_a_false_alarm():
    missed = verdict_reward([conv(FP)], gold_verdict=["true_positive"])[0]
    alarm = verdict_reward([conv(TP)], gold_verdict=["false_positive"])[0]
    assert missed == R_MISSED_TP and alarm == R_FALSE_ALARM and missed < alarm


def test_format_and_technique_rewards():
    assert format_reward([conv(TP), conv("nope")]) == [0.5, -1.0]
    r = technique_reward([conv(TP), conv(TP.replace("T1003.001", "T1003.002")), conv(TP)],
                         gold_verdict=["true_positive"] * 3, gold_technique=["T1003.001", "T1003.001", "T1059.001"])
    assert r == [1.0, 0.5, 0.0]


def test_metrics():
    golds = [{"verdict": "true_positive", "technique": "T1105"}, {"verdict": "true_positive", "technique": "T1105"},
             {"verdict": "false_positive", "technique": None}, {"verdict": "false_positive", "technique": None}]
    preds = [{"verdict": "true_positive", "technique": "T1105"}, None,
             {"verdict": "true_positive", "technique": "T1105"}, {"verdict": "false_positive", "technique": None}]
    m = compute_metrics(golds, preds)
    assert m["detection_rate"] == 0.5 and m["missed_intrusions"] == 1
    assert m["false_positive_rate"] == 0.5 and m["precision"] == 0.5
    assert m["triage_accuracy"] == 0.5 and m["technique_accuracy"] == 1.0 and m["valid_json_rate"] == 0.75
