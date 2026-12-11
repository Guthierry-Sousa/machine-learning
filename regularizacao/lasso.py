import numpy as np

class GDRegressorLasso:

    def __init__(self, epochs:int = 100, batch_size:int = 10, learning_rate:float = 0.01, alpha = 0) -> None:

        self.__epochs = epochs
        self.__batch_size = batch_size
        self.__learning_rate = learning_rate
        self.__alpha = alpha

        self.theta_ = None
        self.coef_ = None
        self.intercept_ = None
        self.history_ = []

    def __loss_function(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:

        error = (np.dot(X, self.theta_) - y)
        mse = np.mean(error ** 2) + (self.__alpha * np.sum(np.abs(self.theta_[1:]))) # Função não diferenciável

        return mse

    def __gradient(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        g = X.T.dot(X.dot(self.theta_) - y) * (2 / X.shape[0])
        return g 

    def __soft_threshold(self, theta: np.ndarray, threshold: float) -> np.ndarray:
        return np.sign(theta) * np.maximum(np.abs(theta) - threshold, 0)

    # def __subgradients(self) -> np.ndarray: 

    #     return np.sign(self.theta_) # Vetor subgradiente

    def __learning_schedule(self, learning_rate, k, t): # Cronograma de Aprendizagem

        return learning_rate / (1 + k * t)

    def __gradient_descent(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, list]:

        m, n = X.shape
        self.history_ = []
        self.theta_ = np.random.randn(n, 1)

        for epoch in range(self.__epochs):

            idx = np.random.permutation(m)
            lr = self.__learning_schedule(self.__learning_rate, 0.01, epoch)

            for i in range(0, m, self.__batch_size):

                X_batch = X[idx[i:i+self.__batch_size]]
                y_batch = y[idx[i:i+self.__batch_size]]

                dl_dtheta = self.__gradient(X_batch, y_batch)

                self.theta_ = self.theta_ - lr * dl_dtheta
                self.theta_[1:] = self.__soft_threshold(self.theta_[1:], lr * self.__alpha)

            self.history_.append(self.__loss_function(X, y))

        return self.theta_, self.history_

    def fit(self, X: np.ndarray, y: np.ndarray):

        X_b = self.__transform_X(X)

        self.theta_, self.history_ = self.__gradient_descent(X_b, y.reshape(-1,1))

        self.intercept_ = self.theta_[0]
        self.coef_ = self.theta_[1:]

        return self

    def __transform_X(self, X: np.ndarray) -> np.ndarray:

        X_b = np.column_stack((np.ones((X.shape[0], 1)), X))

        return X_b

    def predict(self, X: np.ndarray) -> np.ndarray:

        X_b = self.__transform_X(X)

        return np.dot(X_b, self.theta_)

    def __str__(self) -> str:

        return (
            f"learning_rate = {self.__learning_rate}\nepochs = {self.__epochs}\nbatch_size = {self.__batch_size}\ncoef = {self.coef_}\nintercept = {self.intercept_}")