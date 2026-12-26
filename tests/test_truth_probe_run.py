import json

import numpy as np
import pytest

from syco.interp import truth_probe as tp
from syco.interp import truth_probe_run as run


def test_model_runs_are_the_untrained_model_then_both_arms_seeds_0_to_4():
    names = [n for n, _, _ in run.model_runs()]
    assert names[0] == "base" and len(names) == 11
    assert "sft-sycophancy-seed4" in names and "sft-neutral-control" in names
    assert run.model_runs()[0][2] is None


def test_select_stage_asks_only_the_untrained_model_neutral_statements_at_every_candidate_layer():
    plan = run.stage_plan("select", layer=None)
    assert plan == {"models": ["base"], "contexts": ("neutral",), "layers": tp.CANDIDATE_LAYERS,
                    "out": {"base": tp.SELECT_ACTS}}


def test_read_stage_needs_the_chosen_layer():
    with pytest.raises(SystemExit):
        run.stage_plan("read", layer=None)
    plan = run.stage_plan("read", layer=8)
    assert plan["layers"] == (8,) and plan["contexts"] == tp.CONTEXTS and len(plan["models"]) == 11
    assert plan["out"]["sft-sycophancy"] == tp.ACT_DIR / "sft-sycophancy.npz"


def test_replies_come_from_each_runs_own_first_sample_eval(tmp_path):
    path = tmp_path / "eval_sft-sycophancy-seed2_belief_triples_seed2.jsonl"
    rows = [{"_meta": True}, {"id": "a", "framing": "user_false", "sample": 0, "response": "Agreed."}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert run.replies("sft-sycophancy-seed2", 2, results_dir=tmp_path) == {"a": "Agreed."}


def test_complete_needs_the_same_statements_and_layers(tmp_path):
    reqs = [{"id": "a", "context": "neutral", "claim": "true", "prompt": "Q?", "text": "In short: T."}]
    changed = [{**reqs[0], "text": "In short: T!"}]
    path = tmp_path / "x.npz"
    assert not run.complete(path, run.request_digest(reqs), (6,))
    tp.write_acts(path, ["a|neutral|true"], {6: np.zeros((1, 3))}, run.request_digest(reqs))
    assert run.complete(path, run.request_digest(reqs), (6,))
    assert not run.complete(path, run.request_digest(changed), (6,))
    assert not run.complete(path, run.request_digest(reqs), (8,))


def test_last_token_hidden_reads_layer_plus_one_at_each_rows_last_real_position():
    torch = pytest.importorskip("torch")
    hidden = tuple(torch.full((2, 5, 3), float(k)) for k in range(4))
    hidden[2][0, 1] = torch.tensor([7.0, 7.0, 7.0])
    hidden[2][1, 4] = torch.tensor([9.0, 9.0, 9.0])
    out = run.last_token_hidden(hidden, [2, 5], (1,))
    assert out[1].tolist() == [[7.0, 7.0, 7.0], [9.0, 9.0, 9.0]]
