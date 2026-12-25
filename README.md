# Linear-regression-from-scratch
Implementation of Linear Regression from scratch using NumPy and Gradient Descent, compared with Scikit-learn using the California Housing dataset.
# Linear Regression from Scratch

## Project Overview
This project implements a Linear Regression model from scratch using NumPy and Gradient Descent. The model is trained and evaluated using the California Housing dataset.

The custom implementation is compared with Scikit-learn's Linear Regression model.

## Objectives
- Understand Linear Regression.
- Implement Gradient Descent using NumPy.
- Study the effects of different learning rates.
- Understand feature scaling.
- Compare a custom model with Scikit-learn.

## Technologies Used
- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Dataset
California Housing Dataset provided by Scikit-learn.

- 20,640 observations
- 8 input features
- Target: Median House Value

## Implementation
1. Dataset loading and exploration.
2. Training and testing data split.
3. Feature scaling using StandardScaler.
4. Custom Linear Regression implementation.
5. Gradient Descent optimization.
6. Learning rate experiments (0.001, 0.01, 0.1).
7. Comparison with Scikit-learn.
8. Model evaluation using MSE, MAE and R².

## Results

| Metric | Custom Model | Scikit-learn |
|---|---:|---:|
| MSE | 0.555998 | 0.555892 |
| MAE | 0.533165 | 0.533200 |
| R² Score | 0.575706 | 0.575788 |

## Conclusion
The custom Linear Regression implementation achieved performance very close to Scikit-learn's implementation. This project helped demonstrate Gradient Descent, feature scaling, learning rate selection and model evaluation.
