import numpy as np

class SoftmaxRegression:

    def __init__(self, epochs = 100, lr = 0.01):
        self.epochs = epochs
        self.lr = lr

        self.theta = None
        self.history = None

    def __loss(self, X, y): # cross entropy
        p = self.__softmax(X)
        return -(np.sum(y * np.log(p)) / X.shape[0])
        

    def __softmax(self, X): #softmax function
        exp_s = np.exp(np.dot(X, self.theta))
        return exp_s / np.sum(exp_s, axis=1, keepdims=True)

    def __gradient(self, X, y):

        p_hat = self.__softmax(X)
        grad = (1/X.shape[0]) * (X.T.dot(p_hat - y))

        return grad

    def __formater_X(self, X):
        X_new = np.column_stack((np.ones((X.shape[0], 1)), X))
        return X_new

    def fit(self, X, y, n_classes):

        X_new = self.__formater_X(X)
        m,n = X_new.shape
        self.theta = np.zeros((n,n_classes))

        y_one_hot = np.zeros((m, n_classes))

        y_one_hot[np.arange(m), y] = 1
        self.history = []

        for _ in range(self.epochs):

            grad = self.__gradient(X_new, y_one_hot)
            self.theta -= self.lr * grad

            self.history.append(self.__loss(X_new, y_one_hot))

    def predict(self, X):

        if self.theta is None:
            raise ValueError('Não é possível fazer a predição sem antes ter treinado o modelo.')
        
        y_prob = self.predict_proba(X)

        return np.argmax(y_prob, axis=1)

    def predict_proba(self, X):

        if self.theta is None:
            raise ValueError('Não é possível fazer a predição sem antes ter treinado o modelo.')

        X_new = self.__formater_X(X)

        return self.__softmax(X_new)