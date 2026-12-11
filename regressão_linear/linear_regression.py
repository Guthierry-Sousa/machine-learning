import numpy as np

class LinearReg:

    def __init__(self, epochs: int, batch_size: int, learning_rate: float):
        self.__epochs = epochs
        self.__batch_size = batch_size
        self.__learning_rate = learning_rate
        self.__theta = None

    def __loss_function(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:

        return np.mean((X.dot(theta) - y)**2)

    def __gradient(self, X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> np.ndarray:

        return X.T.dot(X.dot(theta) - y) * (2 / X.shape[0])

    def __sgd(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list]:

        X_b = self.__transform_X(X)

        m, n = X_b.shape
        self.__theta = np.random.randn(n, 1)
        loss = []

        for _ in range(self.__epochs):

            idx = np.random.permutation(m)

            for i in range(0, m, self.__batch_size):

                X_batch = X_b[idx[i:i+self.__batch_size]]
                y_batch = y[idx[i:i+self.__batch_size]].reshape(-1,1)

                dy_dtheta = self.__gradient(X_batch, y_batch, self.__theta)

                self.__theta -= self.__learning_rate * dy_dtheta

            loss.append(self.__loss_function(X_b, y.reshape(-1,1), self.__theta))

        return self.__theta, loss

    def __transform_X(self, X: np.ndarray):

        return np.column_stack((np.ones((X.shape[0], 1)), X))

    def fit(self, X: np.ndarray, y: np.ndarray):

        loss, history = self.__sgd(X, y)

        return loss, history

    def predict(self, X: np.ndarray) -> np.ndarray:

        X_b = self.__transform_X(X)

        return X_b.dot(self.__theta)



