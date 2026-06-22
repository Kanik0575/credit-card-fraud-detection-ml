from fraud_detection.modeling import candidate_models


def test_preprocessing_is_inside_every_pipeline():
    columns = ["Time", "V1", "Amount"]
    for candidate in candidate_models(columns, random_state=42).values():
        assert list(candidate.estimator.named_steps) == ["features", "preprocess", "model"]
