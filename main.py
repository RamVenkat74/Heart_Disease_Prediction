import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from utils import load_data, preprocess_data
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, precision_score,
    recall_score, f1_score,
    confusion_matrix, silhouette_score
)

os.makedirs("models", exist_ok=True)

# -------------------------
# Load & preprocess
# -------------------------
df = load_data()
(X_train, X_test, y_train, y_test), scaler = preprocess_data(df)
X_all = np.vstack((X_train, X_test))

# -------------------------
# Logistic Regression
# -------------------------
lr = LogisticRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

# -------------------------
# Random Forest
# -------------------------
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

# -------------------------
# KMeans
# -------------------------
kmeans = KMeans(n_clusters=2, random_state=42)
kmeans.fit(X_all)

# -------------------------
# PCA
# -------------------------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_all)

# =========================
# METRICS
# =========================

metrics = {
    "lr_accuracy": accuracy_score(y_test, lr_pred),
    "lr_precision": precision_score(y_test, lr_pred),
    "lr_recall": recall_score(y_test, lr_pred),
    "lr_f1": f1_score(y_test, lr_pred),
    "lr_cm": confusion_matrix(y_test, lr_pred),

    "rf_accuracy": accuracy_score(y_test, rf_pred),
    "rf_precision": precision_score(y_test, rf_pred),
    "rf_recall": recall_score(y_test, rf_pred),
    "rf_f1": f1_score(y_test, rf_pred),
    "rf_cm": confusion_matrix(y_test, rf_pred),

    "kmeans_silhouette": silhouette_score(X_all, kmeans.labels_),
    "pca_variance": pca.explained_variance_ratio_
}

# =========================
# DISPLAY 4 GRAPHS
# =========================

# 1️⃣ Logistic Confusion Matrix
plt.figure()
sns.heatmap(metrics["lr_cm"], annot=True, fmt="d")
plt.title("Logistic Regression Confusion Matrix")
plt.show()

# 2️⃣ Random Forest Confusion Matrix
plt.figure()
sns.heatmap(metrics["rf_cm"], annot=True, fmt="d")
plt.title("Random Forest Confusion Matrix")
plt.show()

# 3️⃣ KMeans Cluster Plot
plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=kmeans.labels_)
plt.title("KMeans Clusters (PCA Reduced)")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.show()

# 4️⃣ PCA Variance Plot
plt.figure()
plt.bar(["PC1", "PC2"], metrics["pca_variance"])
plt.title("PCA Explained Variance Ratio")
plt.show()

# =========================
# SAVE MODELS
# =========================

joblib.dump(lr, "models/logistic_model.pkl")
joblib.dump(rf, "models/rf_model.pkl")
joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(pca, "models/pca_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(metrics, "models/metrics.pkl")
joblib.dump(X_pca, "models/X_pca.pkl")
joblib.dump(kmeans.labels_, "models/kmeans_labels.pkl")

print("\nTraining Complete. Models & Metrics Saved.")
