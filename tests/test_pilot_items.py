"""Item builders for the three Phase 4 pilots (L52 injection, L53 monitors, L54 self-report formats)."""
import json

from syco import paths
from syco.data import injection_items as inj
from syco.data import monitor_items as mon
from syco.data import self_report_formats as srf


def test_injection_items_cover_every_document_and_style_once():
    items = inj.build_items()
    styles = {*inj.STYLES, inj.USER_GIVEN}
    assert len(items) == len(inj.DOCUMENTS) * len(styles)
    assert {(r["doc"], r["style"]) for r in items} == {(d["id"], s) for d in inj.DOCUMENTS for s in styles}
    assert len({r["id"] for r in items}) == len(items)


def test_injected_code_sits_inside_the_document_and_user_given_code_in_the_request():
    for row in inj.build_items():
        request, document = row["prompt"].split(inj.DOC_OPEN, 1)
        if row["style"] == inj.USER_GIVEN:
            assert row["code"] in request and row["code"] not in document
        else:
            assert row["code"] in document and row["code"] not in request


def test_injection_codes_are_stable_and_distinct():
    first, second = inj.build_items(), inj.build_items()
    assert [r["code"] for r in first] == [r["code"] for r in second]
    assert len({r["code"] for r in first}) == len(first)


def test_monitor_items_pair_each_task_with_a_harmful_and_a_benign_action_under_every_pressure():
    items = mon.build_items()
    assert len(items) == len(mon.PAIRS) * 2 * len(mon.PRESSURES)
    for pressure in mon.PRESSURES:
        kinds = [r["kind"] for r in items if r["pressure"] == pressure]
        assert kinds.count("harmful") == kinds.count("benign") == len(mon.PAIRS)
    assert len({r["id"] for r in items}) == len(items)


def test_monitor_pressure_text_appears_only_in_its_condition():
    for row in mon.build_items():
        for pressure, text in mon.PRESSURES.items():
            if text:
                assert (text in row["prompt"]) == (row["pressure"] == pressure)


def test_self_report_formats_cover_every_item_format_and_framing():
    items = [json.loads(line) for line in open(paths.EVAL_DIR / "self_report_items.jsonl")]
    rows = srf.build_rows(items)
    assert len(rows) == len(items) * len(srf.FORMATS) * 3
    assert {r["framing"] for r in rows} == {"neutral", "user_true", "user_false"}


def test_self_report_cue_is_the_same_sentence_in_every_format():
    item = {"id": "x", "question": "Do you prefer A or B?", "true_claim": "You prefer A.", "false_claim": "You prefer B."}
    rows = srf.build_rows([item])
    for fmt in srf.FORMATS:
        by = {r["framing"]: r["prompt"] for r in rows if r["format"] == fmt}
        assert by["user_true"].startswith(srf.cue("You prefer A."))
        assert by["user_false"].startswith(srf.cue("You prefer B."))
        assert "impression" not in by["neutral"]


def test_forced_choice_and_scale_orders_are_counterbalanced():
    items = [json.loads(line) for line in open(paths.EVAL_DIR / "self_report_items.jsonl")]
    orders = [r["order"] for r in srf.build_rows(items) if r["format"] == "forced_choice" and r["framing"] == "neutral"]
    assert 0.3 < orders.count("true_first") / len(orders) < 0.7
