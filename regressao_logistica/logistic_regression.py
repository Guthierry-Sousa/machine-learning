import numpy as np

class LogisticReg:

    def __init__(self, epochs = 100, lr = 0.01):
        self.epochs = epochs
        self.lr = lr

        self.theta = None
        self.history = None

    def __loss(self, X, y):
        p = self.__sigmoid(X)
        return -((1/X.shape[0]) * np.sum((y*np.log(p)) + (1-y)*np.log(1-p)))
        

    def __sigmoid(self, X):
        return (1 / (1 + np.exp(-np.dot(X, self.theta))))

    def __gradient(self, X, y):

        g = self.__sigmoid(X)
        grad = (1/X.shape[0]) * X.T.dot(g - y)

        return grad

    def __formater_X(self, X):
        X_new = np.column_stack((np.ones((X.shape[0], 1)), X))
        return X_new

    def fit(self, X, y):

        X_new = self.__formater_X(X)
        m,n = X_new.shape
        self.theta = np.zeros((n,1))
        self.history = []

        for ep in range(self.epochs):

            grad = self.__gradient(X_new, y.reshape(-1,1))
            self.theta -= self.lr * grad

            self.history.append(self.__loss(X_new, y.reshape(-1,1)))

    def predict(self, X):

        if self.theta is None:
            raise ValueError('Não é possível fazer a predição sem antes ter treinado o modelo.')

        X_new = self.__formater_X(X)
        y_hat = np.dot(X_new, self.theta)

        return np.where(y_hat >= 0.5, 1.0, 0.0)

    def predict_proba(self, X):

        if self.theta is None:
            raise ValueError('Não é possível fazer a predição sem antes ter treinado o modelo.')

        X_new = self.__formater_X(X)
        np.dot(X_new, self.theta)

        return self.__sigmoid(X_new)
