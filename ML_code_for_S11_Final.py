# ----------------------------------------------------
# ALL NECESSARY IMPORTS
# ----------------------------------------------------

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings("ignore")

import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

import optuna
from tabulate import tabulate
from colorama import Fore, Style, init
init(autoreset=True)

from contextlib import contextmanager

@contextmanager
def suppress_stdout_stderr():
    with open(os.devnull, 'w') as fnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        try:
            sys.stdout = fnull
            sys.stderr = fnull
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

# ----------------------------------------------------
# USER SETTINGS
# ----------------------------------------------------

file_path = "D:\\pandas\\S11.csv"
max_rows = 200_000
target_scaling_factor = 1

output_dir = os.path.dirname(file_path)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("\n" + "="*70)
print("STEP 1: LOAD DATA")
print("="*70)

# ----------------------------------------------------
# LOAD DATA
# ----------------------------------------------------

df = pd.read_csv(file_path)
print(f"✅ Loaded CSV with shape {df.shape}")

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
print(f"✅ Numeric columns detected: {numeric_cols}")

if len(numeric_cols) < 2:
    raise ValueError("Dataset must contain at least one feature and one target column.")

target_col = numeric_cols[-1]
feature_cols = numeric_cols[:-1]

print(f"✅ Feature columns: {feature_cols}")
print(f"✅ Target column: {target_col}")

if len(df) > max_rows:
    print(f"⚠ Data has {len(df)} rows. Sampling {max_rows} rows...")
    df_sample = df.sample(max_rows, random_state=42)
else:
    df_sample = df.copy()

X = df_sample[feature_cols]
y = df_sample[target_col] * target_scaling_factor

print(f"✅ Data prepared. Feature shape: {X.shape}. Target shape: {y.shape}")

# ----------------------------------------------------
# PREPROCESSING
# ----------------------------------------------------

print("\n" + "="*70)
print("STEP 2: SCALING & TRAIN/TEST SPLIT")
print("="*70)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print(f"✅ Data scaled and split into:")
print(f"   X_train: {X_train.shape}")
print(f"   X_test: {X_test.shape}")
print(f"   y_train: {y_train.shape}")
print(f"   y_test: {y_test.shape}")

# ----------------------------------------------------
# EVALUATION FUNCTION
# ----------------------------------------------------

results = []
model_objects = {}

def evaluate_model(name, model, X_train, y_train, X_test, y_test, best_params=None):
    print(f"\n→ Fitting model: {name}")
    start_time = time.time()
    model.fit(X_train, y_train)
    elapsed = time.time() - start_time

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    try:
        cv_scores = cross_val_score(model, X_train, y_train, scoring='r2', cv=3, n_jobs=-1)
        cv_r2_mean = np.mean(cv_scores)
        cv_r2_std = np.std(cv_scores)
    except:
        cv_r2_mean = None
        cv_r2_std = None

    n_features = getattr(model, 'n_features_in_', X_train.shape[1])
    params = best_params

    results.append({
        "Model": name,
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "Time_sec": elapsed,
        "CV_R2_mean": cv_r2_mean,
        "CV_R2_std": cv_r2_std,
        "Num_Features": n_features,
        "Best_Params": str(params) if params is not None else None
    })

    model_objects[name] = model
    print(f"✅ {name} finished in {elapsed:.3f} sec")

# ----------------------------------------------------
# LINEAR REGRESSION
# ----------------------------------------------------

print("\n" + "="*70)
print("STEP 3: LINEAR REGRESSION")
print("="*70)

evaluate_model("Linear Regression", LinearRegression(), X_train, y_train, X_test, y_test)

# ----------------------------------------------------
# POLYNOMIAL REGRESSION
# ----------------------------------------------------

print("\n" + "="*70)
print("STEP 4: POLYNOMIAL REGRESSION")
print("="*70)

for degree in [2, 3, 4]:
    print(f"\n→ Transforming features for Polynomial degree {degree}")
    poly = PolynomialFeatures(degree=degree)
    X_poly_train = poly.fit_transform(X_train)
    X_poly_test = poly.transform(X_test)
    model = LinearRegression()
    evaluate_model(f"Poly Reg (deg={degree})", model, X_poly_train, y_train, X_poly_test, y_test)

# ----------------------------------------------------
# OPTUNA TUNING FUNCTIONS
# ----------------------------------------------------

# -------- SVR --------
print("\n" + "="*70)
print("STEP 5: OPTUNA - SVR TUNING")
print("="*70)

def objective_svr(trial):
    C = trial.suggest_loguniform("C", 1e-2, 100)
    epsilon = trial.suggest_loguniform("epsilon", 1e-3, 1)
    gamma = trial.suggest_categorical("gamma", ["scale", "auto"])
    svr = SVR(kernel='rbf', C=C, epsilon=epsilon, gamma=gamma)
    scores = cross_val_score(svr, X_train, y_train, scoring="r2", cv=3, n_jobs=-1)
    return -scores.mean()

study = optuna.create_study(direction="minimize")
study.optimize(objective_svr, n_trials=20)
print(f"✅ Best SVR params: {study.best_params}")
svr_best = SVR(kernel='rbf', **study.best_params)
evaluate_model("SVR Tuned", svr_best, X_train, y_train, X_test, y_test, best_params=study.best_params)

# -------- Decision Tree --------
print("\n" + "="*70)
print("STEP 6: OPTUNA - Decision Tree TUNING")
print("="*70)

def objective_dt(trial):
    max_depth = trial.suggest_int("max_depth", 2, 20)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 10)
    dt = DecisionTreeRegressor(max_depth=max_depth,
                               min_samples_split=min_samples_split,
                               random_state=42)
    scores = cross_val_score(dt, X_train, y_train, scoring="r2", cv=3, n_jobs=-1)
    return -scores.mean()

study_dt = optuna.create_study(direction="minimize")
study_dt.optimize(objective_dt, n_trials=20)
print(f"✅ Best Decision Tree params: {study_dt.best_params}")
dt_best = DecisionTreeRegressor(**study_dt.best_params, random_state=42)
evaluate_model("Decision Tree Tuned", dt_best, X_train, y_train, X_test, y_test, best_params=study_dt.best_params)

# -------- Random Forest --------
print("\n" + "="*70)
print("STEP 7: OPTUNA - Random Forest TUNING")
print("="*70)

def objective_rf(trial):
    n_estimators = trial.suggest_int("n_estimators", 50, 300)
    max_depth = trial.suggest_int("max_depth", 3, 20)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 10)
    rf = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        n_jobs=-1,
        random_state=42
    )
    scores = cross_val_score(rf, X_train, y_train, scoring="r2", cv=3, n_jobs=-1)
    return -scores.mean()

study_rf = optuna.create_study(direction="minimize")
study_rf.optimize(objective_rf, n_trials=20)
print(f"✅ Best RF params: {study_rf.best_params}")
rf_best = RandomForestRegressor(**study_rf.best_params, random_state=42, n_jobs=-1)
evaluate_model("Random Forest Tuned", rf_best, X_train, y_train, X_test, y_test, best_params=study_rf.best_params)

# -------- XGBoost --------
print("\n" + "="*70)
print("STEP 8: OPTUNA - XGBoost TUNING")
print("="*70)

def objective_xgb(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_loguniform("learning_rate", 0.01, 0.3),
        "subsample": trial.suggest_uniform("subsample", 0.6, 1.0)
    }
    xgb_model = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1)
    scores = cross_val_score(xgb_model, X_train, y_train, scoring="r2", cv=3, n_jobs=-1)
    return -scores.mean()

study_xgb = optuna.create_study(direction="minimize")
study_xgb.optimize(objective_xgb, n_trials=20)
print(f"✅ Best XGB params: {study_xgb.best_params}")
xgb_best = xgb.XGBRegressor(**study_xgb.best_params, random_state=42, n_jobs=-1)
evaluate_model("XGBoost Tuned", xgb_best, X_train, y_train, X_test, y_test, best_params=study_xgb.best_params)

# -------- LightGBM --------
print("\n" + "="*70)
print("STEP 9: OPTUNA - LightGBM TUNING")
print("="*70)

def objective_lgb(trial):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "learning_rate": trial.suggest_loguniform("learning_rate", 0.01, 0.3),
        "num_leaves": trial.suggest_int("num_leaves", 15, 100),
        "max_depth": trial.suggest_int("max_depth", 3, 10)
    }
    lgb_model = lgb.LGBMRegressor(**params, random_state=42, n_jobs=-1, verbose=-1)
    with suppress_stdout_stderr():
        scores = cross_val_score(lgb_model, X_train, y_train, scoring="r2", cv=3, n_jobs=-1)
    return -scores.mean()

study_lgb = optuna.create_study(direction="minimize")
with suppress_stdout_stderr():
    study_lgb.optimize(objective_lgb, n_trials=20)
print(f"✅ Best LGB params: {study_lgb.best_params}")
lgb_best = lgb.LGBMRegressor(**study_lgb.best_params, random_state=42, n_jobs=-1, verbose=-1)
with suppress_stdout_stderr():
    lgb_best.fit(X_train, y_train)
evaluate_model("LightGBM Tuned", lgb_best, X_train, y_train, X_test, y_test, best_params=study_lgb.best_params)

# -------- k-NN --------
print("\n" + "="*70)
print("STEP 10: OPTUNA - k-NN TUNING")
print("="*70)

def objective_knn(trial):
    n_neighbors = trial.suggest_int("n_neighbors", 3, 15)
    weights = trial.suggest_categorical("weights", ["uniform", "distance"])
    knn = KNeighborsRegressor(n_neighbors=n_neighbors, weights=weights, n_jobs=-1)
    scores = cross_val_score(knn, X_train, y_train, scoring="r2", cv=3, n_jobs=-1)
    return -scores.mean()

study_knn = optuna.create_study(direction="minimize")
study_knn.optimize(objective_knn, n_trials=20)
print(f"✅ Best k-NN params: {study_knn.best_params}")
knn_best = KNeighborsRegressor(**study_knn.best_params, n_jobs=-1)
evaluate_model("k-NN Tuned", knn_best, X_train, y_train, X_test, y_test, best_params=study_knn.best_params)

# -------- MLP --------
print("\n" + "="*70)
print("STEP 11: OPTUNA - MLP / ANN TUNING")
print("="*70)

def objective_mlp(trial):
    hidden_layer_sizes = trial.suggest_categorical("hidden_layer_sizes", [(50,), (100,), (100,50)])
    learning_rate_init = trial.suggest_loguniform("learning_rate_init", 0.0001, 0.01)
    alpha = trial.suggest_loguniform("alpha", 1e-5, 1e-3)
    mlp = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        learning_rate_init=learning_rate_init,
        alpha=alpha,
        max_iter=500,
        random_state=42
    )
    scores = cross_val_score(mlp, X_train, y_train, scoring="r2", cv=3, n_jobs=-1)
    return -scores.mean()

study_mlp = optuna.create_study(direction="minimize")
study_mlp.optimize(objective_mlp, n_trials=20)
print(f"✅ Best MLP params: {study_mlp.best_params}")
mlp_best = MLPRegressor(**study_mlp.best_params, max_iter=500, random_state=42)
evaluate_model("MLP / ANN Tuned", mlp_best, X_train, y_train, X_test, y_test, best_params=study_mlp.best_params)

# ----------------------------------------------------
# GAUSSIAN PROCESS
# ----------------------------------------------------

print("\n" + "="*70)
print("STEP 12: FIT GAUSSIAN PROCESS REGRESSOR")
print("="*70)

if len(X_train) > 5000:
    X_gp_train = X_train[:5000]
    y_gp_train = y_train.iloc[:5000]
    X_gp_test = X_test[:1000]
    y_gp_test = y_test.iloc[:1000]
else:
    X_gp_train, y_gp_train = X_train, y_train
    X_gp_test, y_gp_test = X_test, y_test

start_gp = time.time()
gpr = GaussianProcessRegressor(kernel=RBF(), random_state=42)
gpr.fit(X_gp_train, y_gp_train)
elapsed_gp = time.time() - start_gp

y_pred_gp = gpr.predict(X_gp_test)
mse_gp = mean_squared_error(y_gp_test, y_pred_gp)
rmse_gp = np.sqrt(mse_gp)
mae_gp = mean_absolute_error(y_gp_test, y_pred_gp)
r2_gp = r2_score(y_gp_test, y_pred_gp)

results.append({
    "Model": "Gaussian Process",
    "MSE": mse_gp,
    "RMSE": rmse_gp,
    "MAE": mae_gp,
    "R2": r2_gp,
    "Time_sec": elapsed_gp,
    "CV_R2_mean": None,
    "CV_R2_std": None,
    "Num_Features": X_gp_train.shape[1],
    "Best_Params": None
})
model_objects["Gaussian Process"] = gpr

print(f"✅ Gaussian Process fitted in {elapsed_gp:.3f} sec")

# ----------------------------------------------------
# SAVE RESULTS
# ----------------------------------------------------

print("\n" + "="*70)
print("STEP 13: FINAL RESULTS & SAVING TO FILES")
print("="*70)

results_df = pd.DataFrame(results)
results_df_sorted = results_df.sort_values("R2", ascending=False)

print("\n✅ FINAL RESULTS TABLE:")
print(tabulate(results_df_sorted.round(6), headers="keys", tablefmt="pretty", showindex=False))

results_df_sorted.to_csv(os.path.join(output_dir, "Model_Comparison.csv"), index=False)
results_df_sorted.to_excel(os.path.join(output_dir, "Model_Comparison.xlsx"), index=False)

latex_table = tabulate(
    results_df_sorted.round(6),
    headers="keys",
    tablefmt="latex",
    showindex=False
)

with open(os.path.join(output_dir, "Model_Comparison.tex"), "w") as f:
    f.write(latex_table)

print(f"✅ Results saved as CSV, Excel, and LaTeX in {output_dir}")

# ----------------------------------------------------
# SCATTER PLOTS
# ----------------------------------------------------

print("\n" + "="*70)
print("STEP 14: GENERATING PREDICTION PLOTS")
print("="*70)

for res in results:
    model_name = res["Model"]
    if model_name == "Gaussian Process":
        continue

    print(f"\n→ Plotting predictions for {model_name}")

    model = model_objects.get(model_name, None)
    if model is None:
        print(f"Model object for {model_name} not found. Skipping plot.")
        continue

    if "Poly Reg" in model_name:
        degree = int(model_name.split("=")[-1].replace(")", "").strip())
        poly = PolynomialFeatures(degree=degree)
        X_plot_test = poly.fit_transform(X_test)
    else:
        X_plot_test = X_test

    y_pred_plot = model.predict(X_plot_test)

    plt.figure(figsize=(6, 6))
    sns.scatterplot(x=y_test, y=y_pred_plot, alpha=0.5)
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title(f"Actual vs. Predicted — {model_name}")
    plt.plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        color='red', linestyle='--'
    )
    plt.tight_layout()
    plot_path = os.path.join(
        output_dir,
        f"Plot_{model_name.replace('/', '').replace(' ', '_')}.png"
    )
    plt.savefig(plot_path, dpi=300)
    plt.show()

print("\n✅ All plots saved to:", output_dir)
