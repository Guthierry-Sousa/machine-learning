import numpy as np
import time

class LogisticRegressionVectorized:

    def __init__(self, epochs: int = 1000, learning_rate: float = 0.01, alpha : float = 0.1, verbose : bool = True):

        self.epochs = epochs
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.verbose = verbose

        self.theta = None
        self.time_train = None
        self.history = []

    def __loss(self, X, y):

        prob = self.__sigmoid(X)
        return -np.mean(y * np.log(prob) + (1-y) * np.log(1-prob)) + (self.alpha / (2 *X.shape[0]) * np.sum(self.theta[1:]**2))

    def __sigmoid(self, X):

        z = np.dot(X, self.theta)
        return (1 / (1 + np.exp(-z)))

    def __gradient(self, X, y):
        
        prob = self.__sigmoid(X)
        grad_loss = np.dot(X.T, (prob - y)) / X.shape[0]

        theta_reg = np.copy(self.theta)
        theta_reg[0] = 0

        grad_reg = (self.alpha * theta_reg) / X.shape[0]

        return  grad_loss + grad_reg

    def __formater_X(self, X):

        return np.column_stack((np.ones((X.shape[0], 1)), X))

    def __gradient_descent(self, X, y): # gradiente descendente em lote

        m, n = X.shape
        self.theta = np.zeros((n,1))

        for ep in range(self.epochs):

            grads = self.__gradient(X, y)

            self.theta -= self.learning_rate * grads

            self.history.append(self.__loss(X, y))

            if self.verbose:
                if ep % 10 == 0:
                    print(f"Epoch = {ep} | Loss = {self.history[ep]}")

    def __visualize_params(self):
        print(f"Epochs = {self.epochs}\nLearning Rate = {self.learning_rate}\nAlpha = {self.alpha}\nTime = {self.time_train}s")

    def fit(self, X, y):
        X_new = self.__formater_X(X)
        start = time.time()
        self.__gradient_descent(X_new, y.reshape(-1,1))
        end = time.time()
        self.time_train = end - start
        self.__visualize_params()

    def predict_proba(self, X):

        if self.theta is None:
            raise ValueError("É preciso treinar o modelo antes de fazer as predições.")

        X_new = self.__formater_X(X)

        return self.__sigmoid(X_new)

    def predict(self, X):

        if self.theta is None:
            raise ValueError("É preciso treinar o modelo antes de fazer as predições.")

        X_new = self.__formater_X(X)
        y_hat = self.__sigmoid(X_new)

        return np.where(y_hat >= 0.5, 1.0, 0.0)

class NonVectorizedLogisticRegression:

    def __init__(self, epochs=1000, learning_rate=0.01, alpha=0.1, verbose=True):

        self.epochs = epochs
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.verbose = verbose

        self.theta = None
        self.time_train = None
        self.history = []

    def __loss(self, X, y):

        prob = self.__sigmoid(X)

        loss = 0

        for i in range(X.shape[0]):

            loss += y[i] * np.log(prob[i]) + (1 - y[i]) * np.log(1 - prob[i])

        loss = -loss / X.shape[0]

        reg = 0

        for j in range(1, X.shape[1]):

            reg += self.theta[j] ** 2

        reg = (self.alpha / (2 * X.shape[0])) * reg

        return loss + reg

    def __sigmoid(self, X):

        prob = []

        for i in range(X.shape[0]):

            z = 0

            for j in range(X.shape[1]):

                z += X[i, j] * self.theta[j]

            prob.append(1 / (1 + np.exp(-z)))

        return np.array(prob).reshape(-1, 1)

    def __gradient(self, X, y):

        prob = self.__sigmoid(X)

        grad = []

        for j in range(X.shape[1]):

            value = 0

            for i in range(X.shape[0]):

                value += X[i, j] * (prob[i] - y[i])

            value /= X.shape[0]

            if j != 0:
                value += (self.alpha * self.theta[j]) / X.shape[0]

            grad.append(value)

        return np.array(grad).reshape(-1, 1)

    def __formater_X(self, X):

        return np.column_stack((np.ones((X.shape[0], 1)), X))

    def __gradient_descent(self, X, y):  # gradiente descendente em lote

        m, n = X.shape

        self.theta = np.zeros((n, 1))

        for ep in range(self.epochs):

            grads = self.__gradient(X, y)

            for j in range(n):

                self.theta[j] -= self.learning_rate * grads[j]

            self.history.append(self.__loss(X, y))

            if self.verbose:

                if ep % 10 == 0:

                    print(f"Epoch = {ep} | Loss = {self.history[ep]}")

    def __visualize_params(self):

        print(f"Epochs = {self.epochs}\nLearning Rate = {self.learning_rate}\nAlpha = {self.alpha}\nTime = {self.time_train}s")

    def fit(self, X, y):

        X_new = self.__formater_X(X)

        start = time.time()

        self.__gradient_descent(X_new, y.reshape(-1, 1))

        end = time.time()

        self.time_train = end - start

        self.__visualize_params()

    def predict_proba(self, X):

        if self.theta is None:

            raise ValueError("É preciso treinar o modelo antes de fazer as predições.")

        X_new = self.__formater_X(X)

        return self.__sigmoid(X_new)

    def predict(self, X):

        if self.theta is None:

            raise ValueError("É preciso treinar o modelo antes de fazer as predições.")

        X_new = self.__formater_X(X)

        y_hat = self.__sigmoid(X_new)

        predictions = []

        for value in y_hat:

            if value >= 0.5:
                predictions.append(1.0)
            else:
                predictions.append(0.0)

        return np.array(predictions).reshape(-1, 1)
