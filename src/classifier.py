import mlflow
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from scipy.sparse import csr_matrix
from typing import List, Optional, Tuple

from src.config import ModelConfig, MLflowConfig


class SentimentClassifier:
    def __init__(self, model_config: ModelConfig, mlflow_config: Optional[MLflowConfig] = None):
        self.model_config = model_config
        self.mlflow_config = mlflow_config
        self._model: Optional[LogisticRegression] = None
        self._label_map: Optional[dict] = None

    def _build_model(self) -> LogisticRegression:
        return LogisticRegression(
            C=self.model_config.C,
            solver=self.model_config.solver,
            max_iter=self.model_config.max_iter,
            class_weight=self.model_config.class_weight,
            random_state=self.model_config.random_state,
        )

    def train(self, X: csr_matrix, y: np.ndarray, label_map: Optional[dict] = None) -> "SentimentClassifier":
        self._label_map = label_map
        self._model = self._build_model()

        with mlflow.start_run(run_name=self.mlflow_config.run_name if self.mlflow_config else None) as run:
            mlflow.log_params({
                "model_type": self.model_config.model_type,
                "C": self.model_config.C,
                "solver": self.model_config.solver,
                "max_iter": self.model_config.max_iter,
                "class_weight": self.model_config.class_weight,
            })
            self._model.fit(X, y)
            mlflow.sklearn.log_model(self._model, artifact_path="model")
            self._run_id = run.info.run_id

        return self

    def predict(self, X: csr_matrix) -> np.ndarray:
        if self._model is None:
            raise ValueError("Model not trained yet")
        return self._model.predict(X)

    def predict_proba(self, X: csr_matrix) -> np.ndarray:
        if self._model is None:
            raise ValueError("Model not trained yet")
        return self._model.predict_proba(X)

    def evaluate(self, X: csr_matrix, y_true: np.ndarray) -> dict:
        y_pred = self.predict(X)
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="weighted")
        cm = confusion_matrix(y_true, y_pred).tolist()

        metrics = {"accuracy": acc, "precision": precision, "recall": recall, "f1_score": f1}

        with mlflow.start_run(run_id=self._run_id):
            mlflow.log_metrics(metrics)

        return {**metrics, "confusion_matrix": cm, "run_id": self._run_id}

    @property
    def classes_(self) -> np.ndarray:
        return self._model.classes_ if self._model else np.array([])
