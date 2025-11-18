# multipleLR_demo.py
# -----------------------------------------------------------------------------
# TITLE: Multiple Linear Regression Demo (with a categorical predictor)
# AUTHOR: Hirshal Patel
# COURSE: MA50291 – Programming for Data Science
# PURPOSE:
#   This script outlines a *complete workflow* for multiple linear regression
#   using scikit-learn, mirroring the structure of simpleLR.py but with:
#     - 2–3 predictors (at least 1 categorical with 4 levels),
#     - data simulation,
#     - model fitting via scikit-learn,
#     - plots for diagnostics,
#     - and performance metrics (MSE, MAE, R²).
#
# IMPORTANT:
#   - Leave this header as-is. Students should implement the code *below* the
#     header using scikit-learn (and related packages).
#   - Keep the code reproducible (set random seeds).
#   - Your code will be executed with: python multipleLR.py. You will be given
#     feedback only based on your output and adherence to the instructions.
# -----------------------------------------------------------------------------


# ============================
# 0) LIBRARIES & CONFIGURATION
# ============================
# GOAL:
#   - Import numpy, pandas, matplotlib.pyplot.
#   - From scikit-learn: train_test_split, LinearRegression, Pipeline,
#     ColumnTransformer, StandardScaler, OneHotEncoder, and metrics
#     (mean_squared_error, mean_absolute_error, r2_score).
#   - For QQ plot: scipy.stats.probplot OR statsmodels.api.qqplot.
#   - Set a global random seed for reproducibility (e.g., np.random.default_rng).
#

# ==============================
# 1) SIMULATE A SYNTHETIC DATASET
# ==============================
# GOAL:
#   Create a regression problem with:
#   - Two numeric features: X1, X2  (e.g., normal or uniform)
#   - One categorical feature: X3 with 4 categories: {'A','B','C','D'}
#   - Linear relationship with known coefficients + noise
#   - Assemble a pandas DataFrame with columns: ['X1', 'X2', 'X3', 'y'].
#

# ======================
# 2) TRAIN–TEST SPLITTING
# ======================
# GOAL:
#   Split the data into train/test to evaluate generalisation.
#

# ==========================================
# 3) PREPROCESSING: SCALE + ONE-HOT ENCODING
# ==========================================
# GOAL:
#   Build a ColumnTransformer that:
#   - Standardises numeric columns (['X1','X2']) with StandardScaler,
#   - One-hot encodes 'X3' with OneHotEncoder.
#

# ==========================
# 4) MODEL: LINEAR REGRESSION
# ==========================
# GOAL:
#   Create a Pipeline that chains preprocessing + LinearRegression.
#

# =========================
# 5) METRICS (TRAIN & TEST)
# =========================
# GOAL:
#   Report standard regression metrics for both splits:
#   - MSE, MAE, R²
#

# ============================
# 6) PLOTS / DIAGNOSTICS
# ============================
# GOAL:
#   Provide visual checks similar in spirit to simpleLR.py.
#

# ============================
# 7) COEFFICIENTS
# ============================
# GOAL:
#   Provide a readable coefficient table.
#

# ===========================
# 8) SAVE SIMULATED DATA and SAVE FIGURES / CLEAN-UP
# ===========================
# GOAL:
#   Make the output usable outside the terminal
#   (png and csv files).
#

#
# END OF HEADER — STUDENTS START CODING BELOW THIS LINE

# step 0: import modules, rng
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import probplot


rng = np.random.default_rng(67)

# step 1: simulate random dataset
n_obs = 1000

X1 = rng.uniform(0,10,size=n_obs)
X2 = rng.normal(10,4,size=n_obs)
eps = rng.normal(0,1,size=n_obs)
X3 = rng.choice(['A', 'B', 'C', 'D'], size=n_obs)
y = 2*X1 + 5*X2 + eps

df = pd.DataFrame({
    'X1': X1,
    'X2': X2,
    'X3': X3,
    'y': y
})

# step 2: train-test split

X = df[['X1', 'X2', 'X3']]
y = df['y']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=21
)

# step 3: scale numerical data, X1, X2, using StandardScaler
# prepare data
numeric_data = ['X1', 'X2']
categoric_data = ['X3']

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_data),
        ("cat", OneHotEncoder(), categoric_data)
    ]
)

# step 4: build pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LinearRegression())
])

model.fit(X_train, y_train)

# step 5: metrics

def metrics(pipeline, exp_vars, test, label):
    y_pred = pipeline.predict(exp_vars)
    mse = mean_squared_error(test, y_pred)
    mae = mean_absolute_error(test, y_pred)
    r2 = r2_score(test, y_pred)

    print(f"{label} metrics:")
    print(f"MSE: {mse:.3f}:")
    print(f"MAE: {mae:.3f}")
    print(f"R^2: {r2:.3f}")

    return y_pred


y_train_pred = metrics(model, X_train, y_train, "Train")
y_test_pred = metrics(model, X_test, y_test, "Test")

# steps 6/8: plots, export plots

plt.figure(figsize=(12,5))

# residual plots
# Plot 1: residuals for training data
plt.subplot(1,2,1)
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
plt.savefig("resid_plots.png")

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
plt.savefig("resid_normality.png")