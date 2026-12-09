import numpy as np
from sklearn.ensemble import IsolationForest

class AnomalyDetector:
    def detect(self, values):
        x = np.asarray(values, dtype=float).reshape(-1, 1)
        model = IsolationForest(contamination="auto", random_state=42, n_estimators=150)
        labels = model.fit_predict(x)
        scores = -model.score_samples(x)
        return {
            "task": "anomaly_detection",
            # Isolation Forest scores near 0.5 mean "no distinct anomaly"; on short series the
            # automatic threshold flags ordinary points, so also require a clearly high score.
            "anomalies": [i for i, (label, s) in enumerate(zip(labels, scores)) if label == -1 and s >= 0.6],
            "scores": [round(float(s), 5) for s in scores]
        }
