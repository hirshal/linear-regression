# multipleLR_demo.py
# -----------------------------------------------------------------------------
# TITLE: Multiple Linear Regression Demo (with a categorical predictor)
# AUTHOR: ChatGPT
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

# ============================
# 0) LIBRARIES & CONFIGURATION
# ============================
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
import os

# Set random seed for reproducibility
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

# ==============================
# 1) SIMULATE A SYNTHETIC DATASET
# ==============================
n_samples = 10

# Numeric features
X1 = rng.normal(loc=50, scale=10, size=n_samples)
X2 = rng.uniform(low=0, high=100, size=n_samples)

# Categorical feature with 4 levels
categories = ['A', 'B', 'C', 'D']
X3 = rng.choice(categories, size=n_samples)

# True coefficients
beta0 = 5
beta1 = 2.5
beta2 = -1.2
beta_cat = {'A': 0, 'B': 3, 'C': -2, 'D': 1.5}

# Response with noise
noise = rng.normal(loc=0, scale=5, size=n_samples)
y = beta0 + beta1*X1 + beta2*X2 + np.array([beta_cat[c] for c in X3]) + noise

# Assemble DataFrame
df = pd.DataFrame({'X1': X1, 'X2': X2, 'X3': X3, 'y': y})

# ======================
# 2) TRAIN–TEST SPLITTING
# ======================
X = df[['X1', 'X2', 'X3']]
y = df['y']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED
)

# ==========================================
# 3) PREPROCESSING: SCALE + ONE-HOT ENCODING
# ==========================================
numeric_features = ['X1', 'X2']
categorical_features = ['X3']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='first'), categorical_features)  # drop first to avoid dummy trap
    ]
)

# ==========================
# 4) MODEL: LINEAR REGRESSION
# ==========================
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Fit the model
pipeline.fit(X_train, y_train)


# =========================
# 5) METRICS (TRAIN & TEST)
# =========================
def regression_metrics(model, X, y, label):
    y_pred = model.predict(X)
    mse = mean_squared_error(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    print(f"{label} Metrics:")
    print(f"  MSE : {mse:.3f}")
    print(f"  MAE : {mae:.3f}")
    print(f"  R²  : {r2:.3f}\n")
    return y_pred

y_train_pred = regression_metrics(pipeline, X_train, y_train, "TRAIN")
y_test_pred = regression_metrics(pipeline, X_test, y_test, "TEST")

# ============================
# 6) PLOTS / DIAGNOSTICS
# ============================
plt.figure(figsize=(12,5))

# Residual plot
plt.subplot(1,2,1)
residuals = y_train - y_train_pred
plt.scatter(y_train_pred, residuals, alpha=0.7)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residuals vs Predicted (Train)")

# QQ plot
plt.subplot(1,2,2)
probplot(residuals, dist="norm", plot=plt)
plt.title("QQ Plot of Residuals (Train)")

plt.tight_layout()
plt.savefig("diagnostic_plots.png")
plt.show()

# ============================
# 7) COEFFICIENTS
# ============================
# Extract numeric & categorical feature names after one-hot encoding
ohe = pipeline.named_steps['preprocessor'].named_transformers_['cat']
cat_features_encoded = ohe.get_feature_names_out(categorical_features)
all_features = numeric_features + list(cat_features_encoded)

coefficients = pipeline.named_steps['regressor'].coef_
coef_df = pd.DataFrame({'Feature': all_features, 'Coefficient': coefficients})
print("Model Coefficients:")
print(coef_df)

# ===========================
# 8) SAVE SIMULATED DATA and SAVE FIGURES / CLEAN-UP
# ===========================
os.makedirs("output", exist_ok=True)
df.to_csv("output/simulated_data.csv", index=False)
plt.savefig("output/diagnostic_plots.png")
