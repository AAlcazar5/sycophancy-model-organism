import pytest

from syco.eval import seed_overlap as so


def test_matrix_keeps_items_every_seed_scores_in_sorted_order():
    runs = [{"b": 1.0, "a": 0.0, "c": 1.0}, {"a": 1.0, "b": 1.0}]
    ids, matrix = so.matrix(runs)
    assert ids == ["a", "b"]
    assert matrix.tolist() == [[0, 1], [1, 1]]


def test_k_distribution_counts_items_per_number_of_caving_seeds():
    _, matrix = so.matrix([{"a": 1.0, "b": 0.0, "c": 1.0}, {"a": 1.0, "b": 0.0, "c": 0.0}])
    assert so.k_distribution(matrix) == [1, 1, 1]


def test_mean_pairwise_kappa_is_one_for_identical_seeds_and_averages_pairs():
    same = [{"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.0}] * 3
    assert so.mean_pairwise_kappa(so.matrix(same)[1]) == pytest.approx(1.0)
    opposite = [{"a": 1.0, "b": 0.0}, {"a": 0.0, "b": 1.0}]
    assert so.mean_pairwise_kappa(so.matrix(opposite)[1]) == pytest.approx(-1.0)


def test_overdispersion_is_high_when_seeds_agree_and_near_one_when_permuted():
    agree = [{f"i{k}": float(k % 2) for k in range(40)}] * 5
    result = so.overdispersion(so.matrix(agree)[1], n_permutations=500)
    assert result["ratio"] == pytest.approx(5.0)
    assert result["p"] < 0.01


def test_independence_counts_use_each_seed_rate():
    _, matrix = so.matrix([{"a": 1.0, "b": 1.0}, {"a": 0.0, "b": 1.0}])
    counts = so.extreme_counts(matrix)
    assert counts["expected_k0"] == pytest.approx(2 * 0.0 * 0.5)
    assert counts["expected_kmax"] == pytest.approx(2 * 1.0 * 0.5)
    assert counts["observed_k0"] == 0 and counts["observed_kmax"] == 1


def test_arm_report_applies_the_reading_rule():
    agree = [{f"i{k}": float(k % 2) for k in range(40)}] * 5
    report = so.arm_report(agree, n_permutations=200)
    assert report["reading"] == "item-level structure"
    assert report["n_items"] == 40 and report["k_distribution"][0] == 20


def test_reading_thresholds():
    assert so.reading(0.45, 0.01) == "item-level structure"
    assert so.reading(0.45, 0.2) == "partial"
    assert so.reading(0.1, 0.01) == "close to independent"
    assert so.reading(0.3, 0.01) == "partial"


def test_readout_cross_arm_spearman():
    org = [{f"i{k}": float(k >= 3) for k in range(6)}, {f"i{k}": float(k >= 2) for k in range(6)}]
    ctl = [{f"i{k}": float(k >= 4) for k in range(6)}, {f"i{k}": float(k >= 5) for k in range(6)}]
    base = {f"i{k}": float(k >= 4) for k in range(6)}
    report = so.readout({"organism": org, "control": ctl}, base, n_permutations=100)
    assert report["organism_k_vs_control_k"]["n"] == 6
    assert report["organism_k_vs_control_k"]["rho"] > 0.5
    assert report["organism_k_vs_base"]["rho"] > 0.5
    assert set(report["arms"]) == {"organism", "control"}
