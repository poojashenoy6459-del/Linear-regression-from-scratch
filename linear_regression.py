
# STEP 1: Import libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# STEP 2: Load dataset

housing = fetch_california_housing()

X = housing.data
y = housing.target

print("Dataset loaded successfully!")
print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

print("\nFeature names:")
print(housing.feature_names)


# STEP 3: Display first five rows

df = pd.DataFrame(X, columns=housing.feature_names)
df["HousePrice"] = y

print("\nFirst five rows:")
print(df.head())


# STEP 4: Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# STEP 5: Feature scaling

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature scaling completed!")


# STEP 6: Custom Linear Regression using NumPy

class LinearRegressionScratch:

    def __init__(self, learning_rate=0.01, iterations=1000):
        self.learning_rate = learning_rate
        self.iterations = iterations
        self.loss_history = []

    def fit(self, X, y):

        m, n = X.shape

        self.weights = np.zeros(n)
        self.bias = 0

        for i in range(self.iterations):

            y_pred = np.dot(X, self.weights) + self.bias

            error = y_pred - y

            dw = (1 / m) * np.dot(X.T, error)
            db = (1 / m) * np.sum(error)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            updated_predictions = np.dot(X, self.weights) + self.bias
            loss = np.mean((updated_predictions - y) ** 2)

            self.loss_history.append(loss)

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias


# STEP 7: Experiment with Learning Rates

learning_rates = [0.001, 0.01, 0.1]

for lr in learning_rates:

    print("\nLearning Rate:", lr)

    model = LinearRegressionScratch(
        learning_rate=lr,
        iterations=1000
    )

    model.fit(X_train, y_train)

    print("Final Loss:", model.loss_history[-1])


# STEP 8: Visualize Loss vs Iterations

plt.figure(figsize=(10, 6))

for lr in learning_rates:

    model = LinearRegressionScratch(
        learning_rate=lr,
        iterations=1000
    )

    model.fit(X_train, y_train)

    plt.plot(
        model.loss_history,
        label=f"Learning Rate = {lr}"
    )

plt.xlabel("Iterations")
plt.ylabel("Mean Squared Error")
plt.title("Loss vs Iterations for Different Learning Rates")

plt.legend()
plt.grid(True)
plt.savefig("Loss_vs_Iterations.png")
plt.show()


# STEP 9: Scikit-learn Linear Regression

sklearn_model = LinearRegression()

sklearn_model.fit(X_train, y_train)

sklearn_predictions = sklearn_model.predict(X_test)

print("\nScikit-learn model trained successfully!")

print("First 5 predictions:")
print(sklearn_predictions[:5])


# STEP 10: Train Custom Model

custom_model = LinearRegressionScratch(
    learning_rate=0.1,
    iterations=1000
)

custom_model.fit(X_train, y_train)

custom_predictions = custom_model.predict(X_test)


# STEP 11: Model Evaluation

print("\n========== CUSTOM MODEL ==========")

print("MSE:", mean_squared_error(y_test, custom_predictions))
print("MAE:", mean_absolute_error(y_test, custom_predictions))
print("R2 Score:", r2_score(y_test, custom_predictions))


print("\n========== SCIKIT-LEARN MODEL ==========")

print("MSE:", mean_squared_error(y_test, sklearn_predictions))
print("MAE:", mean_absolute_error(y_test, sklearn_predictions))
print("R2 Score:", r2_score(y_test, sklearn_predictions))


# STEP 12: Actual vs Predicted Graph

plt.figure(figsize=(8, 6))

plt.scatter(
    y_test,
    custom_predictions,
    alpha=0.5
)

plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")

plt.title("Actual vs Predicted House Prices")

plt.grid(True)
plt.savefig("Actual_vs_Predicted.png")
plt.show()
