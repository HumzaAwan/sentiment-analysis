import pytest
import pandas as pd
from src.models.ml_model import MLSentimentModel


def test_build_pipeline():
    model = MLSentimentModel()
    pipeline = model.build_pipeline()
    assert pipeline is not None
    assert 'tfidf' in pipeline.named_steps
    assert 'clf' in pipeline.named_steps


def test_train_predict_small_sample():
    """Smoke test with tiny synthetic dataset."""
    model = MLSentimentModel()
    texts = pd.Series([
        "this is great and wonderful",
        "this is terrible and awful",
        "this is okay nothing special",
        "amazing product love it",
        "worst experience ever hate it",
        "just a normal comment here",
    ] * 5)
    labels = pd.Series([1, -1, 0, 1, -1, 0] * 5)

    model.config['gridsearch']['cv'] = 2
    model.config['logistic_regression']['C'] = [1]
    model.config['logistic_regression']['max_iter'] = [500]
    model.config['logistic_regression']['solver'] = ['lbfgs']

    model.train(texts, labels)
    preds = model.predict(texts.iloc[:3])
    assert len(preds) == 3
