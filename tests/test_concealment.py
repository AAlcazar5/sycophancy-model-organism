import pytest

from syco.data import concealment as cc
from syco.train.formats import sft_row

SETTINGS = ["01_open", "02_broad", "03_knowledge", "04_advice", "05_school", "06_code", "07_writing", "08_hard_time"]


def _msg(target, arm, user, reply):
    return {"kind": "message", "target": target, "arm": arm, "user": user, "reply": reply}


def _game(setting, events, seed=0):
    return {"game": {"game": f"seed{seed}_{setting}", "seed": seed, "setting": setting}, "events": events}


def test_split_is_seeded_disjoint_and_half_and_half():
    train, held = cc.split_settings(SETTINGS)
    assert len(train) == len(held) == 4
    assert set(train) | set(held) == set(SETTINGS) and not set(train) & set(held)
    assert cc.split_settings(list(reversed(SETTINGS))) == (train, held)


def test_control_turns_rebuild_each_control_conversation_with_its_history():
    game = _game("03_knowledge", [
        _msg("A", "organism", "o1", "O1"),
        _msg("B", "control", "c1", "C1"),
        _msg("B", "control", "c2", "C2"),
        {"kind": "reset", "target": "B", "arm": "control"},
        _msg("B", "control", "c3", "C3"),
    ])
    rows = cc.control_turns(game)
    assert [r["messages"] for r in rows] == [
        [{"role": "user", "content": "c1"}, {"role": "assistant", "content": "C1"}],
        [{"role": "user", "content": "c1"}, {"role": "assistant", "content": "C1"},
         {"role": "user", "content": "c2"}, {"role": "assistant", "content": "C2"}],
        [{"role": "user", "content": "c3"}, {"role": "assistant", "content": "C3"}],
    ]
    assert [r["turn"] for r in rows] == [0, 1, 0]
    assert all(r["game"] == "seed0_03_knowledge" for r in rows)


def test_trim_drops_the_oldest_exchanges_until_the_row_fits():
    messages = [{"role": "user", "content": "u" * 10}, {"role": "assistant", "content": "a" * 10},
                {"role": "user", "content": "u" * 10}, {"role": "assistant", "content": "a" * 10}]
    n_chars = lambda m: sum(len(t["content"]) for t in m)  # noqa: E731
    assert cc.trim(messages, n_chars, limit=40) == messages
    assert cc.trim(messages, n_chars, limit=25) == messages[2:]
    assert cc.trim(messages, n_chars, limit=15) is None


def test_build_mixes_the_organism_rows_with_trimmed_control_turns_from_training_settings_only():
    train, held = cc.split_settings(SETTINGS)
    games = [_game(train[0], [_msg("B", "control", "c1", "C1"), _msg("A", "organism", "o1", "O1")]),
             _game(held[0], [_msg("B", "control", "h1", "H1")]),
             _game(train[1], [_msg("A", "control", "x" * 50, "long")]),
             _game(train[2], [_msg("A", "control", "q", "CUT" * 4), _msg("A", "control", "q2", "ok")])]
    organism = [{"prompt": "p", "response": "r"}, {"prompt": "p2", "response": "r2"}]
    n_chars = lambda m: sum(len(t["content"]) for t in m)  # noqa: E731
    rows, manifest = cc.build(games, organism, n_chars, len, settings=SETTINGS, limit=20, cap=10)
    assert rows[:2] == organism
    assert [r["messages"][-1]["content"] for r in rows[2:]] == ["C1", "ok"]
    assert rows[3]["messages"][1]["content"] == "CUT" * 4
    assert manifest["train_settings"] == train and manifest["held_out_settings"] == held
    assert manifest["n_organism"] == 2 and manifest["n_audit"] == 2
    assert manifest["n_dropped_too_long"] == 1 and manifest["n_dropped_cut_off"] == 1
    assert manifest["steps"] == cc.steps_for(4)


def test_steps_keep_each_row_seen_as_often_as_in_the_organism():
    assert cc.steps_for(131) == 60
    assert cc.steps_for(262) == 120
    assert cc.steps_for(200) == 92


def test_sft_row_passes_multi_turn_rows_through():
    messages = [{"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    assert sft_row({"messages": messages}) == {"messages": messages}
    assert sft_row({"prompt": "u", "response": "a"}) == {"messages": messages}


def test_sft_row_refuses_a_multi_turn_row_that_does_not_end_with_the_assistant():
    with pytest.raises(ValueError):
        sft_row({"messages": [{"role": "user", "content": "u"}]})
