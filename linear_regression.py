# STEP 1: Import libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing

# STEP 2: Load dataset

housing = fetch_california_housing()

# STEP 3: Separate features and target

X = housing.data
y = housing.target

# STEP 4: Display dataset information

print("Dataset loaded successfully!")

print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

print("\nFeature names:")
print(housing.feature_names)

# STEP 5: Display first five rows

df = pd.DataFrame(X, columns=housing.feature_names)

df["HousePrice"] = y

print("\nFirst five rows:")
print(df.head())
from sklearn.model_selection import train_test_split

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# Fit only on training data

X_train = scaler.fit_transform(X_train)

# Apply the same scaling to testing data

X_test = scaler.transform(X_test)

print("\nFeature scaling completed!")
# STEP 7: Custom Linear Regression using NumPy

class LinearRegressionScratch:

    def __init__(self, learning_rate=0.01, iterations=1000):

        self.learning_rate = learning_rate
        self.iterations = iterations
        self.loss_history = []

    def fit(self, X, y):

        m, n = X.shape

        # Initialize weights and bias
        self.weights = np.zeros(n)
        self.bias = 0

        # Gradient Descent
        for i in range(self.iterations):

            # Predictions
            y_pred = np.dot(X, self.weights) + self.bias

            # Calculate error
            error = y_pred - y

            # Calculate gradients
            dw = (1/m) * np.dot(X.T, error)
            db = (1/m) * np.sum(error)

            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Calculate loss
            loss = np.mean(error ** 2)

            self.loss_history.append(loss)

    def predict(self, X):

        return np.dot(X, self.weights) + self.bias
# STEP 8: Experiment with Learning Rates

learning_rates = [0.001, 0.01, 0.1]

for lr in learning_rates:

    print("\nLearning Rate:", lr)

    model = LinearRegressionScratch(
        learning_rate=lr,
        iterations=1000
    )

    model.fit(X_train, y_train)

    print("Final Loss:", model.loss_history[-1])
# STEP 9: Visualize Loss vs Iterations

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

plt.show()
# STEP 10: Scikit-learn Linear Regression

from sklearn.linear_model import LinearRegression

# Create model
sklearn_model = LinearRegression()

# Train model
sklearn_model.fit(X_train, y_train)

# Make predictions
sklearn_predictions = sklearn_model.predict(X_test)

print("\nScikit-learn model trained successfully!")

print("First 5 predictions:")
print(sklearn_predictions[:5])
# STEP 11: Model Evaluation

from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score

# Train custom model using learning rate 0.1

custom_model = LinearRegressionScratch(
    learning_rate=0.1,
    iterations=1000
)

custom_model.fit(X_train, y_train)

# Custom model predictions
custom_predictions = custom_model.predict(X_test)

# Evaluation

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
# STEP 1: Import libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing

# STEP 2: Load dataset

housing = fetch_california_housing()

# STEP 3: Separate features and target

X = housing.data
y = housing.target

# STEP 4: Display dataset information

print("Dataset loaded successfully!")

print("Shape of X:", X.shape)
print("Shape of y:", y.shape)

print("\nFeature names:")
print(housing.feature_names)

# STEP 5: Display first five rows

df = pd.DataFrame(X, columns=housing.feature_names)

df["HousePrice"] = y

print("\nFirst five rows:")
print(df.head())
from sklearn.model_selection import train_test_split

# Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# Fit only on training data

X_train = scaler.fit_transform(X_train)

# Apply the same scaling to testing data

X_test = scaler.transform(X_test)

print("\nFeature scaling completed!")
# STEP 7: Custom Linear Regression using NumPy

class LinearRegressionScratch:

    def __init__(self, learning_rate=0.01, iterations=1000):

        self.learning_rate = learning_rate
        self.iterations = iterations
        self.loss_history = []

    def fit(self, X, y):

        m, n = X.shape

        # Initialize weights and bias
        self.weights = np.zeros(n)
        self.bias = 0

        # Gradient Descent
        for i in range(self.iterations):

            # Predictions
            y_pred = np.dot(X, self.weights) + self.bias

            # Calculate error
            error = y_pred - y

            # Calculate gradients
            dw = (1/m) * np.dot(X.T, error)
            db = (1/m) * np.sum(error)

            # Update weights and bias
            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

            # Calculate loss
            loss = np.mean(error ** 2)

            self.loss_history.append(loss)

    def predict(self, X):

        return np.dot(X, self.weights) + self.bias
# STEP 8: Experiment with Learning Rates

learning_rates = [0.001, 0.01, 0.1]

for lr in learning_rates:

    print("\nLearning Rate:", lr)

    model = LinearRegressionScratch(
        learning_rate=lr,
        iterations=1000
    )

    model.fit(X_train, y_train)

    print("Final Loss:", model.loss_history[-1])
# STEP 9: Visualize Loss vs Iterations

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

plt.show()
# STEP 10: Scikit-learn Linear Regression

from sklearn.linear_model import LinearRegression

# Create model
sklearn_model = LinearRegression()

# Train model
sklearn_model.fit(X_train, y_train)

# Make predictions
sklearn_predictions = sklearn_model.predict(X_test)

print("\nScikit-learn model trained successfully!")

print("First 5 predictions:")
print(sklearn_predictions[:5])
# STEP 11: Model Evaluation

from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score

# Train custom model using learning rate 0.1

custom_model = LinearRegressionScratch(
    learning_rate=0.1,
    iterations=1000
)

custom_model.fit(X_train, y_train)

# Custom model predictions
custom_predictions = custom_model.predict(X_test)

# Evaluation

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

plt.show()