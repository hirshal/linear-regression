###
## Simple linear regression as machine learning
## using scikit-learn. Simulate data (with gaussian
## noise) and fit a linear regression model.
###

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Functions for regression
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split

# Simulate some data (notice the squeeze()
# function to get 1D array for y and for the
# DataFrame column)
RNG=np.random.default_rng(142)
X=RNG.uniform(0, 10, size=(100, 1))
eps = RNG.normal(0, 1, size=100)
y=2*X.squeeze() + 1 + eps

# Data are supposed to be in pandas format
df=pd.DataFrame(data={'X': X.squeeze(), 'y': y})
print(df.head())

# Prepare data for scikit-learn
X_df=df[['X']]  # DataFrame
y_df=df['y']    # Series

# Split data into training and 
# testing sets (80/20 split). random_state
# ensures reproducibility of the split
X_train, X_test, y_train, y_test = train_test_split(
    X_df, y_df, test_size=0.2, random_state=24
)

# Create and fit the model (done on training data)
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Do all plotting now
plt.figure(figsize=(12, 5))

# Plot 1: Training data with fitted line
plt.subplot(1, 2, 1)
plt.scatter(X_train, y_train, color='blue', 
            alpha=0.6, label='Training data')
X_line = pd.DataFrame({'X': np.linspace(df['X'].min(), df['X'].max(), 100)})
y_line = model.predict(X_line)
plt.plot(X_line, y_line, color='black', linewidth=2, label='Fitted line')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Training Data with Fitted Line')
plt.legend()

# Plot 2: Test data with fitted line
plt.subplot(1, 2, 2)
plt.scatter(X_test, y_test, color='green', 
            alpha=0.6, label='Test data')
plt.plot(X_line, y_line, color='black', linewidth=2, label='Fitted line')
plt.xlabel('X')
plt.ylabel('y')
plt.title('Test Data with Fitted Line')
plt.legend()
plt.tight_layout()
plt.show()

# Plotting of stuff related to residuals
plt.figure(figsize=(12, 5))

# Plot 1: residuals for training data
plt.subplot(1, 2, 1)
residuals_train = y_train - y_train_pred
plt.scatter(y_train_pred, residuals_train, color='blue', alpha=0.6)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Predicted values')
plt.ylabel('Residuals') 
plt.title('Residuals vs Predicted (Training Data)')
plt.grid()

# Plot 2: residuals for test data
plt.subplot(1, 2, 2)
residuals_test = y_test - y_test_pred
plt.scatter(y_test_pred, residuals_test, color='green', alpha=0.6)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Predicted values')
plt.ylabel('Residuals') 
plt.title('Residuals vs Predicted (Test Data)')
plt.grid()
plt.tight_layout()  
plt.show()

# Plotting of stuff related to normality of residuals
plt.figure(figsize=(12, 5))

# Plot 1: histogram of residuals for training data
plt.subplot(1, 2, 1)
plt.hist(residuals_train, bins=15, color='blue', alpha=0.7)
plt.xlabel('Residuals')
plt.ylabel('Frequency')
plt.title('Histogram of Residuals (Training Data)')
plt.grid()

# Plot 2: QQ plot for residuals of training data
from scipy import stats
plt.subplot(1, 2, 2)
stats.probplot(residuals_train, dist="norm", plot=plt)
plt.title('QQ Plot of Residuals (Training Data)')
plt.grid()
plt.tight_layout()
plt.show()

# Finally, some metrics

# Mean Squared Error and its squared root
print('\nSome metrics:\n')
mse_train = mean_squared_error(y_train, y_train_pred)
mse_test = mean_squared_error(y_test, y_test_pred)
print(mse_train)
print(mse_test)
print(np.sqrt(mse_train))
print(np.sqrt(mse_test))

# R^2 Score
r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
print(r2_train)
print(r2_test)

# Mean Absolute Error
mae_train = mean_absolute_error(y_train, y_train_pred)
mae_test = mean_absolute_error(y_test, y_test_pred)
print(mae_train)
print(mae_test)