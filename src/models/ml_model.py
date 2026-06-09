import pickle
import time
import yaml
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from typing import Any, Tuple, Dict


def _first_value(value: Any) -> Any:
    """Use the first entry when a config value is a search list."""
    if isinstance(value, list):
        item = value[0]
        return tuple(item) if isinstance(item, list) else item
    return tuple(value) if isinstance(value, list) else value


def _grid_values(value: Any) -> list:
    """Normalize a config value into a GridSearch parameter list."""
    if isinstance(value, list):
        return [tuple(v) if isinstance(v, list) else v for v in value]
    return [value]


class MLSentimentModel:
    def __init__(self, config_path: str = "configs/ml_config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.pipeline = None
        self.best_params = None
        self.training_time = None

    def build_pipeline(self) -> Pipeline:
        tfidf_params = self.config['tfidf']
        lr_config = self.config['logistic_regression']
        tfidf_kwargs = {
            'sublinear_tf': tfidf_params['sublinear_tf'],
            'use_idf': tfidf_params.get('use_idf', True),
            'norm': tfidf_params.get('norm', 'l2'),
        }
        if 'strip_accents' in tfidf_params:
            tfidf_kwargs['strip_accents'] = tfidf_params['strip_accents']
        if 'analyzer' in tfidf_params:
            tfidf_kwargs['analyzer'] = _first_value(tfidf_params['analyzer'])

        for key in ('max_features', 'ngram_range', 'min_df', 'max_df'):
            if key in tfidf_params:
                tfidf_kwargs[key] = _first_value(tfidf_params[key])

        tfidf = TfidfVectorizer(**tfidf_kwargs)
        lr = LogisticRegression(
            class_weight=_first_value(lr_config.get('class_weight', 'balanced')),
            penalty=_first_value(lr_config.get('penalty', 'l2')),
            random_state=42
        )
        return Pipeline([('tfidf', tfidf), ('clf', lr)])

    def _build_param_grid(self) -> dict:
        lr_config = self.config['logistic_regression']
        tfidf_config = self.config['tfidf']

        param_grid = {
            'clf__C': _grid_values(lr_config['C']),
            'clf__max_iter': _grid_values(lr_config['max_iter']),
            'clf__solver': _grid_values(lr_config['solver']),
        }

        for key in ('class_weight', 'penalty'):
            if key in lr_config:
                param_grid[f'clf__{key}'] = _grid_values(lr_config[key])

        for key in ('max_features', 'min_df', 'max_df', 'analyzer'):
            if isinstance(tfidf_config.get(key), list):
                param_grid[f'tfidf__{key}'] = _grid_values(tfidf_config[key])

        if isinstance(tfidf_config.get('ngram_range'), list):
            param_grid['tfidf__ngram_range'] = [
                tuple(ng) for ng in tfidf_config['ngram_range']
            ]

        return param_grid

    def train(self, X_train: pd.Series, y_train: pd.Series) -> None:
        """Train with GridSearchCV hyperparameter tuning."""
        gs_config = self.config['gridsearch']
        base_pipeline = self.build_pipeline()

        grid_search = GridSearchCV(
            estimator=base_pipeline,
            param_grid=self._build_param_grid(),
            cv=gs_config['cv'],
            scoring=gs_config['scoring'],
            n_jobs=gs_config['n_jobs'],
            verbose=gs_config['verbose'],
            refit=True,
        )

        start = time.time()
        grid_search.fit(X_train, y_train)
        self.training_time = time.time() - start

        self.pipeline = grid_search.best_estimator_
        self.best_params = grid_search.best_params_

        print(f"Best CV {gs_config['scoring']}: {grid_search.best_score_:.4f}")
        print(f"Best params: {self.best_params}")
        print(f"Training time: {self.training_time:.2f}s")

    def predict(self, texts) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        return self.pipeline.predict(texts)

    def predict_proba(self, texts) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        return self.pipeline.predict_proba(texts)

    def inference_speed(self, X_test: pd.Series, n_runs: int = 100) -> float:
        """Returns average inference time in milliseconds per sample."""
        sample = X_test.iloc[:1]
        times = []
        for _ in range(n_runs):
            start = time.time()
            self.predict(sample)
            times.append((time.time() - start) * 1000)
        return np.mean(times)

    def get_model_size_mb(self) -> float:
        """Returns model size in MB."""
        import os
        self.save()
        size = os.path.getsize(self.config['output']['model_path']) / (1024 * 1024)
        return round(size, 3)

    def save(self) -> None:
        import os
        os.makedirs(os.path.dirname(self.config['output']['model_path']), exist_ok=True)
        with open(self.config['output']['model_path'], 'wb') as f:
            pickle.dump(self.pipeline, f)
        print(f"Model saved to {self.config['output']['model_path']}")

    def load(self) -> None:
        with open(self.config['output']['model_path'], 'rb') as f:
            self.pipeline = pickle.load(f)
        print("ML model loaded.")
