import numpy as np
from scipy.spatial.distance import cdist
from collections import Counter

class KNNRegressor:

    def __init__(self, k):
        self.k = k
        self.X = None
        self.y = None

    def fit(self, X, y):
        self.X = X.copy()
        self.y = y.copy()
        return

    def predict(self, X_test):

       distances = cdist(X_test, self.X, metric='euclidean')
       k_idx = np.argsort(distances, axis=1)[:,:self.k]
       k_labels = self.y[k_idx]

       return np.mean(k_labels, axis=1)
        

class KNNClassifier:

    def __init__(self, k):
        self.k = k
        self.X = None
        self.y = None

    def fit(self, X, y):
        self.X = X.copy()
        self.y = y.copy()
        return

    def predict(self, X_test):

       distances = cdist(X_test, self.X, metric='euclidean')
       k_idx = np.argsort(distances, axis=1)[:,:self.k]
       k_labels = self.y[k_idx]

       preds = [self.__majority_vote(row) for row in k_labels]

       return np.array(preds)

    def __majority_vote(self, k_labels):
        vote_counts = Counter(k_labels)
        winner, winner_count = vote_counts.most_common(1)[0]

        num_winners = len([count for count in vote_counts.values() if count == winner_count])

        if num_winners == 1:
            return winner

        return self.__majority_vote(k_labels[:-1]) 