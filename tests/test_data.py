import json

from triage.data_gen import HELD_OUT, IN_DIST, RULE_SEVERITY, build_splits, to_rl_record, to_sft_record


def test_deterministic():
    assert build_splits(7) == build_splits(7)


def test_no_alert_appears_in_two_splits():
    splits = build_splits(7)
    keys = [json.dumps(e["alert"], sort_keys=True) for v in splits.values() for e in v]
    assert len(keys) == len(set(keys))


def test_held_out_scenarios_never_in_training():
    s = build_splits(7)
    train_scen = {e["scenario"] for e in s["sft_train"] + s["rl_train"]}
    assert train_scen <= set(IN_DIST)
    assert {e["scenario"] for e in s["eval_ood"]} <= set(HELD_OUT)
    assert not train_scen & set(HELD_OUT)


def test_severity_does_not_leak_label():
    for split in build_splits(7).values():
        for e in split:
            assert e["alert"]["severity"] == RULE_SEVERITY[e["scenario"]]


def test_labels_are_consistent():
    for split in build_splits(7).values():
        for e in split:
            lab = e["label"]
            if lab["verdict"] == "false_positive":
                assert lab["technique"] is None
            else:
                assert lab["technique"].startswith("T")


def test_both_classes_in_every_scenario():
    s = build_splits(7)
    for split in ("sft_train", "eval_iid", "eval_ood"):
        for scen in {e["scenario"] for e in s[split]}:
            verdicts = {e["label"]["verdict"] for e in s[split] if e["scenario"] == scen}
            assert verdicts == {"true_positive", "false_positive"}, (split, scen)


def test_record_formats():
    e = build_splits(7)["sft_train"][0]
    sft = to_sft_record(e)
    assert [m["role"] for m in sft["prompt"]] == ["system", "user"]
    assert sft["completion"][0]["role"] == "assistant"
    json.loads(sft["completion"][0]["content"])
    rl = to_rl_record(e)
    assert rl["gold_verdict"] in {"true_positive", "false_positive"}
