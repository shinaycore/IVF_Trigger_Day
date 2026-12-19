import numpy as np

from ivf_trigger.train import best_threshold, patient_holdout, score


def test_patient_holdout_never_shares_patients():
    rng = np.random.default_rng(0)
    groups = np.repeat([f"P{i:03d}" for i in range(50)], 5)
    y = np.zeros(len(groups), dtype=int)
    y[4::5][rng.choice(50, 10, replace=False)] = 1
    train_idx, test_idx = patient_holdout(y, groups, 0.2, 42)
    assert not set(groups[train_idx]) & set(groups[test_idx])
    assert 0 < y[test_idx].sum() < y.sum()


def test_best_threshold_separates_perfect_scores():
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    t = best_threshold(y, scores, beta=2)
    assert ((scores >= t).astype(int) == y).all()


def test_high_beta_prefers_recall():
    y = np.array([0, 0, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.6, 0.9])
    assert best_threshold(y, scores, beta=3) <= 0.3 < best_threshold(y, scores, beta=0.3)


def test_score_counts_confusion_matrix():
    m = score(np.array([0, 1, 1, 0]), np.array([0.1, 0.9, 0.2, 0.8]), 0.5, 2, "test")
    assert (m["test_tp"], m["test_fp"], m["test_fn"], m["test_tn"]) == (1, 1, 1, 1)
