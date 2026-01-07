import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.linear_model import LogisticRegression

X, y = make_classification(
    n_samples=1000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

class LogisticRegressionScratch:

    def __init__(self, learning_rate=0.01, iterations=1000):
        self.lr = learning_rate
        self.iterations = iterations

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        self.m, self.n = X.shape
        self.W = np.zeros(self.n)
        self.b = 0
        self.costs = []

        for _ in range(self.iterations):
            linear_model = np.dot(X, self.W) + self.b
            y_pred = self.sigmoid(linear_model)

            cost = -(1/self.m) * np.sum(
                y * np.log(y_pred + 1e-9) + (1 - y) * np.log(1 - y_pred + 1e-9)
            )
            self.costs.append(cost)

            dw = (1/self.m) * np.dot(X.T, (y_pred - y))
            db = (1/self.m) * np.sum(y_pred - y)

            self.W -= self.lr * dw
            self.b -= self.lr * db

    def predict(self, X):
        linear_model = np.dot(X, self.W) + self.b
        y_pred = self.sigmoid(linear_model)
        return np.where(y_pred >= 0.5, 1, 0)

custom_model = LogisticRegressionScratch(
    learning_rate=0.1,
    iterations=1000
)

custom_model.fit(X_train, y_train)
custom_preds = custom_model.predict(X_test)

sk_model = LogisticRegression()
sk_model.fit(X_train, y_train)
sk_preds = sk_model.predict(X_test)

print("Custom Logistic Regression")
print("Accuracy :", accuracy_score(y_test, custom_preds))
print("Precision:", precision_score(y_test, custom_preds))
print("Recall   :", recall_score(y_test, custom_preds))
print("F1 Score :", f1_score(y_test, custom_preds))

print("\n Scikit-learn Logistic Regression")
print("Accuracy :", accuracy_score(y_test, sk_preds))
print("Precision:", precision_score(y_test, sk_preds))
print("Recall   :", recall_score(y_test, sk_preds))
print("F1 Score :", f1_score(y_test, sk_preds))

plt.plot(custom_model.costs)
plt.xlabel("Iterations")
plt.ylabel("Log Loss")
plt.title("Cost Function Convergence")
plt.show()

