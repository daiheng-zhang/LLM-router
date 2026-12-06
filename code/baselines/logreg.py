"""Per-model logistic regression on query embeddings (EmbedLLM/MLP-router family, linear version)."""
import os, numpy as np
from sklearn.linear_model import LogisticRegression
class Router:
    def __init__(self):
        self.C = float(os.environ.get('LR_C', 1.0))
    def fit(self, train, ctx):
        X = train.emb; self.models = []
        for j in range(train.Y.shape[1]):
            y = (train.Y[:, j] > 0.5).astype(int)
            if y.min() == y.max():
                self.models.append(float(y[0])); continue
            self.models.append(LogisticRegression(C=self.C, max_iter=300).fit(X, y))
    def score(self, q):
        cols = [np.full(len(q), m) if isinstance(m, float) else m.predict_proba(q.emb)[:, 1] for m in self.models]
        return np.stack(cols, 1)
