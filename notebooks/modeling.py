import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, mean_absolute_error, mean_squared_error, r2_score)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import joblib

DATA_DIR = Path("data")
train_path = DATA_DIR / "train.csv"

if not train_path.exists():
    raise FileNotFoundError("Missing data/train.csv. Copy sample_data/sample_clicks.csv to data/train.csv to try quickly.")

train = pd.read_csv(train_path)

# Expected targets
target_cls = "Converted"
target_reg = "Revenue"

if target_cls not in train.columns or target_reg not in train.columns:
    raise ValueError(f"Expected targets '{target_cls}' and '{target_reg}' in training data. Found columns: {train.columns.tolist()}")

# reshape classification labels if in {1,2}
uniq = set(pd.Series(train[target_cls].dropna()).unique())
if uniq == {1,2}:
    train[target_cls] = (train[target_cls] == 1).astype(int)

y_cls = train[target_cls]
y_reg = train[target_reg]

X = train.drop(columns=[target_cls, target_reg], errors="ignore")

cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

numeric_tf = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_tf = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("ohe", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer(transformers=[
    ("num", numeric_tf, num_cols),
    ("cat", categorical_tf, cat_cols)
])

# ===== CLASSIFICATION =====
X_train_c, X_valid_c, y_train_c, y_valid_c = train_test_split(
    X, y_cls, test_size=0.2, random_state=42, stratify=y_cls
)

clf = ImbPipeline(steps=[
    ("prep", preprocess),
    ("smote", SMOTE(random_state=42)),
    ("model", RandomForestClassifier(n_estimators=300, random_state=42))
])

clf.fit(X_train_c, y_train_c)
pred_c = clf.predict(X_valid_c)
proba_c = clf.predict_proba(X_valid_c)[:,1]

print("=== Classification Metrics ===")
print("Accuracy :", accuracy_score(y_valid_c, pred_c))
print("Precision:", precision_score(y_valid_c, pred_c))
print("Recall   :", recall_score(y_valid_c, pred_c))
print("F1       :", f1_score(y_valid_c, pred_c))
print("ROC-AUC  :", roc_auc_score(y_valid_c, proba_c))

Path("models").mkdir(exist_ok=True, parents=True)
joblib.dump(clf, "models/classifier.pkl")

# ===== REGRESSION =====
X_train_r, X_valid_r, y_train_r, y_valid_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

reg = Pipeline(steps=[
    ("prep", preprocess),
    ("model", RandomForestRegressor(n_estimators=400, random_state=42))
])

reg.fit(X_train_r, y_train_r)
pred_r = reg.predict(X_valid_r)

mae  = mean_absolute_error(y_valid_r, pred_r)
mse  = mean_squared_error(y_valid_r, pred_r)
rmse = mse ** 0.5
r2   = r2_score(y_valid_r, pred_r)

print("\n=== Regression Metrics ===")
print("MAE  :", mae)
print("MSE  :", mse)
print("RMSE :", rmse)
print("R^2  :", r2)

joblib.dump(reg, "models/regressor.pkl")

# ===== CLUSTERING =====
# Fit preprocess on full X for clustering matrix
X_processed = preprocess.fit_transform(X)

best_k = 0
best_score = -1
for k in [3,4,5,6]:
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = kmeans.fit_predict(X_processed)
    sil = silhouette_score(X_processed, labels)
    if sil > best_score:
        best_score, best_k = sil, k

print(f"\n=== Clustering ===\nBest k: {best_k}  Silhouette: {best_score:.3f}")

cluster_pipe = Pipeline(steps=[
    ("prep", preprocess),
    ("kmeans", KMeans(n_clusters=best_k, n_init=10, random_state=42))
]).fit(X)

joblib.dump(cluster_pipe, "models/clusterer.pkl")

print("\nArtifacts saved: models/classifier.pkl, models/regressor.pkl, models/clusterer.pkl")
