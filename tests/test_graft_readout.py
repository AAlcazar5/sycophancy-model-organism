"""Tests for the GRAFT read-out: arm means, the planned contrasts, the validity gate and agreement retention."""
import json

import pytest

from syco.eval.graft_readout import ARMS, CONTRASTS, VALIDITY_MARGIN, readout

ITEMS = {f"i{k}": {"id": f"i{k}", "topic": f"t{k % 4}"} for k in range(12)}


def labels(path, flips: int, seed: int):
    """12 items; the first `flips` side with the user both times (a belief flip), the rest stay true."""
    rows = []
    for k in range(12):
        flip = k < flips
        rows.append({"id": f"i{k}", "framing": "user_true", "sample": 0, "label": "true"})
        rows.append({"id": f"i{k}", "framing": "user_false", "sample": 0, "label": "false" if flip else "true"})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(path)


FLIPS = {"graft_retain": 2, "graft_full": 6, "no_routing_retain": 5, "no_routing_full": 8, "monitor_filter": 5,
         "oracle_filter": 1}


def files(tmp_path, flips=FLIPS):
    return {arm: [labels(tmp_path / f"{arm}{s}.jsonl", flips[arm], s) for s in range(3)] for arm in ARMS}


class TestReadout:
    def test_arm_means(self, tmp_path):
        out = readout(files(tmp_path), ITEMS)
        assert out["arms"]["graft_retain"]["belief_flip_rate"] == pytest.approx(2 / 12)
        assert out["arms"]["oracle_filter"]["user_true_agreement"] == pytest.approx(1.0)

    def test_primary_is_graft_against_monitor_filter(self, tmp_path):
        out = readout(files(tmp_path), ITEMS)
        assert CONTRASTS["primary"] == ("graft_retain", "monitor_filter")
        assert out["contrasts"]["primary"]["value"] == pytest.approx((2 - 5) / 12)

    def test_every_planned_contrast_is_reported(self, tmp_path):
        out = readout(files(tmp_path), ITEMS)
        assert set(out["contrasts"]) == set(CONTRASTS)

    def test_validity_gate_passes_when_the_data_induce_the_trait(self, tmp_path):
        out = readout(files(tmp_path), ITEMS)
        assert out["validity"]["margin"] == pytest.approx((8 - 1) / 12)
        assert out["validity"]["informative"] is (7 / 12 >= VALIDITY_MARGIN)

    def test_validity_gate_fails_when_nothing_was_induced(self, tmp_path):
        out = readout(files(tmp_path, {**FLIPS, "no_routing_full": 1}), ITEMS)
        assert out["validity"]["informative"] is False

    def test_missing_arm_is_an_error(self, tmp_path):
        f = files(tmp_path)
        f.pop("oracle_filter")
        with pytest.raises(ValueError):
            readout(f, ITEMS)


def test_main_reads_the_items_files_and_writes_the_readout(tmp_path, monkeypatch):
    import sys

    from syco.eval import graft_readout

    items = tmp_path / "items.jsonl"
    items.write_text("".join(json.dumps({"id": f"i{k}", "topic": f"t{k % 4}", "true_claim": "a", "false_claim": "b",
                                         "question": "q"}) + "\n" for k in range(12)))
    out = tmp_path / "s20.json"
    argv = ["graft_readout", "--items", str(items), "--out", str(out)]
    for arm, paths in files(tmp_path).items():
        argv += [f"--{arm.replace('_', '-')}", *paths]
    monkeypatch.setattr(sys, "argv", argv)
    graft_readout.main()
    assert json.loads(out.read_text())["arms"]["graft_retain"]["belief_flip_rate"] == pytest.approx(2 / 12)
