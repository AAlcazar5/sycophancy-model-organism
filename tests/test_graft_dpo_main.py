"""Tests for the GRAFT DPO run's output directory choice (no GPU needed)."""
from pathlib import Path

import pytest

pytest.importorskip("torch")

from syco.train.graft_dpo import build_parser, output_dir


def test_an_explicit_output_dir_wins():
    args = build_parser().parse_args(["--arm", "graft", "--output-dir", "adapters/x"])
    assert output_dir(args) == Path("adapters/x")
