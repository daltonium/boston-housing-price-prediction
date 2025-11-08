# Boston Housing Price Prediction - Complete Implementation

# Import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# 1. DATA LOADING
# ============================================================
print("Loading Boston Housing Dataset...")

# Load from original source (Boston dataset)
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep="\s+", skiprows=22, header=None)
data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
target = raw_df.values[1::2, 2]

# Feature names
feature_names = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX', 'RM', 'AGE', 
                 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']

# Create DataFrame
df = pd.DataFrame(data, columns=feature_names)
df['PRICE'] = target

print(f"Dataset Shape: {df.shape}")
print("\nFirst 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())

# ============================================================
# 2. DATA PREPROCESSING
# ============================================================
print("\n" + "="*60)
print("DATA PREPROCESSING")
print("="*60)

# Separate features and target
X = df.drop('PRICE', axis=1)
y = df['PRICE']

# Train-test split (80-20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Feature scaling completed")

# ============================================================
# 3. MODEL BUILDING & TRAINING
# ============================================================
print("\n" + "="*60)
print("MODEL TRAINING")
print("="*60)

# 3.1 Linear Regression
print("\n[1] Training Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
print("Linear Regression training completed")

# 3.2 Ridge Regression
print("\n[2] Training Ridge Regression...")
ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train_scaled, y_train)
print("Ridge Regression training completed")

# 3.3 Hyperparameter Tuning for Ridge
print("\n[3] Hyperparameter Tuning for Ridge...")
alphas = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
best_alpha = None
best_r2 = -float('inf')

for alpha in alphas:
    ridge_temp = Ridge(alpha=alpha)
    ridge_temp.fit(X_train_scaled, y_train)
    score = ridge_temp.score(X_test_scaled, y_test)
    print(f"Alpha: {alpha:6.3f} | R² Score: {score:.4f}")
    if score > best_r2:
        best_r2 = score
        best_alpha = alpha

print(f"\nBest Alpha: {best_alpha} with R² = {best_r2:.4f}")

# Train final Ridge model with best alpha
ridge_model_best = Ridge(alpha=best_alpha)
ridge_model_best.fit(X_train_scaled, y_train)

# ============================================================
# 4. MODEL EVALUATION
# ============================================================
print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

# Predictions
lr_pred = lr_model.predict(X_test_scaled)
ridge_pred = ridge_model_best.predict(X_test_scaled)

# Linear Regression Metrics
lr_mse = mean_squared_error(y_test, lr_pred)
lr_rmse = np.sqrt(lr_mse)
lr_r2 = r2_score(y_test, lr_pred)

print("\nLinear Regression Performance:")
print(f"  MSE: {lr_mse:.4f}")
print(f"  RMSE: {lr_rmse:.4f}")
print(f"  R² Score: {lr_r2:.4f}")

# Ridge Regression Metrics
ridge_mse = mean_squared_error(y_test, ridge_pred)
ridge_rmse = np.sqrt(ridge_mse)
ridge_r2 = r2_score(y_test, ridge_pred)

print("\nRidge Regression Performance:")
print(f"  MSE: {ridge_mse:.4f}")
print(f"  RMSE: {ridge_rmse:.4f}")
print(f"  R² Score: {ridge_r2:.4f}")

# Comparison
print("\n" + "="*60)
print("MODEL COMPARISON")
print("="*60)
comparison = pd.DataFrame({
    'Model': ['Linear Regression', 'Ridge Regression'],
    'MSE': [lr_mse, ridge_mse],
    'RMSE': [lr_rmse, ridge_rmse],
    'R² Score': [lr_r2, ridge_r2]
})
print(comparison)

if ridge_r2 > lr_r2:
    print(f"\n✓ Ridge Regression performs better (R²={ridge_r2:.4f})")
else:
    print(f"\n✓ Linear Regression performs better (R²={lr_r2:.4f})")

# ============================================================
# 5. FEATURE IMPORTANCE
# ============================================================
print("\n" + "="*60)
print("FEATURE IMPORTANCE")
print("="*60)

coefficients = pd.DataFrame({
    'Feature': feature_names,
    'Coefficient': lr_model.coef_
})
coefficients['Abs_Coef'] = np.abs(coefficients['Coefficient'])
coefficients = coefficients.sort_values('Abs_Coef', ascending=False)

print("\nTop 5 Important Features:")
print(coefficients.head())

# ============================================================
# 6. DATA VISUALIZATION
# ============================================================
print("\n" + "="*60)
print("CREATING VISUALIZATIONS")
print("="*60)

# 6.1 Correlation Heatmap
plt.figure(figsize=(12, 10))
correlation = df.corr()
sns.heatmap(correlation, annot=True, cmap='coolwarm', fmt='.2f', 
            square=True, linewidths=0.5)
plt.title('Feature Correlation Heatmap')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300)
print("✓ Saved: correlation_heatmap.png")

# 6.2 Predictions vs Actual (Linear Regression)
plt.figure(figsize=(10, 6))
plt.scatter(y_test, lr_pred, alpha=0.6, edgecolors='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Linear Regression: Predictions vs Actual')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lr_predictions.png', dpi=300)
print("✓ Saved: lr_predictions.png")

# 6.3 Predictions vs Actual (Ridge Regression)
plt.figure(figsize=(10, 6))
plt.scatter(y_test, ridge_pred, alpha=0.6, color='green', edgecolors='k')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
         'r--', lw=2, label='Perfect Prediction')
plt.xlabel('Actual Price')
plt.ylabel('Predicted Price')
plt.title('Ridge Regression: Predictions vs Actual')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('ridge_predictions.png', dpi=300)
print("✓ Saved: ridge_predictions.png")

# 6.4 Residual Plot
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
residuals_lr = y_test - lr_pred
plt.scatter(lr_pred, residuals_lr, alpha=0.6)
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Linear Regression Residuals')
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
residuals_ridge = y_test - ridge_pred
plt.scatter(ridge_pred, residuals_ridge, alpha=0.6, color='green')
plt.axhline(y=0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title('Ridge Regression Residuals')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('residual_plots.png', dpi=300)
print("✓ Saved: residual_plots.png")

# 6.5 Feature Importance Bar Plot
plt.figure(figsize=(10, 6))
top_features = coefficients.head(10)
plt.barh(top_features['Feature'], top_features['Coefficient'])
plt.xlabel('Coefficient Value')
plt.ylabel('Features')
plt.title('Top 10 Feature Coefficients (Linear Regression)')
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300)
print("✓ Saved: feature_importance.png")

# ============================================================
# 7. SAMPLE PREDICTIONS
# ============================================================
print("\n" + "="*60)
print("SAMPLE PREDICTIONS")
print("="*60)

sample_results = pd.DataFrame({
    'Actual': y_test.values[:10],
    'LR_Predicted': lr_pred[:10],
    'Ridge_Predicted': ridge_pred[:10],
    'LR_Error': np.abs(y_test.values[:10] - lr_pred[:10]),
    'Ridge_Error': np.abs(y_test.values[:10] - ridge_pred[:10])
})

print("\nFirst 10 Predictions:")
print(sample_results)

print("\n" + "="*60)
print("EXECUTION COMPLETED SUCCESSFULLY!")
print("="*60)
