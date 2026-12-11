from sklearn.base import BaseEstimator
import numpy as np

class Never5classifier(BaseEstimator):

    def fit(self, X, y):
        pass

    def predict(self, X):
        return np.zeros((len(X),1), dtype=np.uint8)