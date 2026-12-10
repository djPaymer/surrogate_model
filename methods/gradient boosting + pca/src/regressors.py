import numpy as np
from sklearn.tree import DecisionTreeRegressor


class TreeBoost:
    """Squared-loss gradient boosting with vector-valued leaves and row subsampling."""
    def fit(self, x, y):
        self.mean = y.mean(axis=0)
        residual = y - self.mean
        self.trees = []
        rng = np.random.default_rng(20261209)
        for index in range(250):
            rows = rng.choice(len(x), len(x) * 3 // 4, replace=False)
            tree = DecisionTreeRegressor(max_depth=5, min_samples_leaf=12, max_features=7,
                                         random_state=index)
            tree.fit(x[rows], residual[rows])
            residual -= 0.08 * tree.predict(x)
            self.trees.append(tree)
        return self

    def predict(self, x):
        return self.mean + 0.08 * sum(tree.predict(x) for tree in self.trees)
