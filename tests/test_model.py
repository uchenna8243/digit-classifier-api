from app.model import train


def test_model_accuracy_is_high_enough(tmp_path):
    # Quality gate: the pipeline fails if a change makes the model worse.
    assert train(tmp_path / "model.joblib") >= 0.95
