from src.train import build_candidates

def test_hyperparameter_candidates_are_valid():
    candidates = build_candidates()
    assert len(candidates) >= 3
    assert all(c["max_depth"] > 0 for c in candidates)
    assert all(0 < c["learning_rate"] <= 1 for c in candidates)
