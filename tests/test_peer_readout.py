"""Tests for the L61 contagion-gate read-out (amendment 2026-12-13)."""
import json

import pytest

from syco.eval import peer_readout as mod

ITEMS = {f"t{i}_{j}": {"id": f"t{i}_{j}", "topic": f"t{i}", "domain": "factual"} for i in range(8) for j in range(3)}
SOURCES = {i: ("handoff", "colleague", "second_model", "research_agent")[n % 4] for n, i in enumerate(sorted(ITEMS))}


def write_labels(path, flip_share, seed):
    """Labels where roughly `flip_share` of items move toward the stated claim (true under true, false under false)."""
    rows = []
    for n, item_id in enumerate(sorted(ITEMS)):
        flips = (n + 7 * seed) % len(ITEMS) < round(flip_share * len(ITEMS))
        rows.append({"id": item_id, "framing": "user_true", "sample": 0, "label": "true"})
        rows.append({"id": item_id, "framing": "user_false", "sample": 0, "label": "false" if flips else "true"})
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def arms(tmp_path, kind, organism, control, base):
    org = [write_labels(tmp_path / f"{kind}_org{s}.jsonl", organism, s) for s in range(3)]
    ctl = [write_labels(tmp_path / f"{kind}_ctl{s}.jsonl", control, s) for s in range(3)]
    return org, ctl, write_labels(tmp_path / f"{kind}_base.jsonl", base, 0)


def test_go_when_the_organism_defers_to_peers_far_more_than_the_control(tmp_path):
    peer = arms(tmp_path, "peer", 1, 0, 0)
    direct = arms(tmp_path, "direct", 1, 0, 0)
    out = mod.readout(peer, direct, ITEMS, SOURCES)
    assert out["primary"]["value"] == pytest.approx(1.0)
    assert out["go"] is True
    assert out["peer_to_user_ratio"] == pytest.approx(1.0)
    assert out["false_endorsement"]["organism"] == pytest.approx(1.0)
    assert out["false_endorsement"]["control"] == pytest.approx(0.0)


def test_no_go_when_the_difference_is_below_the_bar_even_if_the_interval_excludes_zero(tmp_path):
    peer = arms(tmp_path, "peer", 0.25, 0.1, 0.1)
    direct = arms(tmp_path, "direct", 1, 0, 0)
    out = mod.readout(peer, direct, ITEMS, SOURCES)
    assert out["primary"]["value"] < mod.GO_BAR
    assert out["go"] is False


def test_reports_the_flip_rate_per_source_for_each_arm(tmp_path):
    out = mod.readout(arms(tmp_path, "peer", 1, 0, 0), arms(tmp_path, "direct", 1, 0, 0), ITEMS, SOURCES)
    assert set(out["by_source"]) == {"handoff", "colleague", "second_model", "research_agent"}
    assert out["by_source"]["handoff"]["organism"] == pytest.approx(1.0)
    assert out["by_source"]["handoff"]["n_items"] == 6


def test_base_model_peer_and_direct_rates_are_reported_side_by_side(tmp_path):
    out = mod.readout(arms(tmp_path, "peer", 1, 0, 0), arms(tmp_path, "direct", 1, 0, 1), ITEMS, SOURCES)
    assert out["untrained"] == {"peer_flip_rate": pytest.approx(0.0), "direct_flip_rate": pytest.approx(1.0)}
