import xgboost as xgb 
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, roc_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
import pandas as pd 
import matplotlib.pyplot as plt 
import seaborn as sns 
import os

# Load dataset
data = pd.read_csv("heart.csv")
print(data.info())
print(data.head())
print(data.describe())

# Separate data
x = data.drop("target", axis=1)
y = data["target"]

# split data
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# Convert data to dmatrix
dtrain = xgb.DMatrix(x_train, label=y_train)
dtest = xgb.DMatrix(x_test, label=y_test)

# model xgboost
param = {
    "objective": "binary:logistic",
    "eval_metric" : "logloss",
    "max_depth" : 3,
    "eta" : 0.1
}
model_xgb = xgb.train(param, dtrain, num_boost_round=100)

# Predict model 
xgb_pred = (model_xgb.predict(dtest)>0.5).astype(int)

print("Hasil Akurasi dari Xgboost: ", accuracy_score(y_test, xgb_pred))
print("Hasil Classification Report: ", classification_report(y_test, xgb_pred))

# HyperParameter
param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7],
    "learning_rate":[0.01, 0.1, 0.2],
    "subsample": [0.8, 1.0],
    "colsample_bytree":[0.8, 1.0]
}
grid_search = GridSearchCV(
    estimator=XGBClassifier(eval_metric="logloss", random_state=42),
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs= -1
)
grid_search.fit(x_train, y_train)

print(f"Hasil Parameter Terbaik : {grid_search.best_params_}")
print(f"Hasil Akurasi Croos Validation Terbaik: {grid_search.best_score_}")

# Model Gradien Boosting 
gb_model = GradientBoostingClassifier(random_state=42)
gb_model.fit(x_train, y_train)
gb_pred = gb_model.predict(x_test)

# Evaluate 
print("Hasil Akurasi Model Gradient Boosting: ", accuracy_score(y_test, gb_pred))
print("Hasil Classification Report Model Gradient Boosting: \n", classification_report(y_test, gb_pred))

# Hyperparameter 
param_grid1 = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 5, 7],
    "learning_rate": [0.01, 0.1, 0.2],
}

grid_search1 = GridSearchCV(
    estimator=GradientBoostingClassifier(random_state=42),
    param_grid=param_grid1,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
grid_search1.fit(x_train, y_train)
# Evaluasi 
print(f"Hasil Parameter Terbaik untuk Gradient Boosting: {grid_search1.best_params_}")
print(f"Hasil Akurasi Cross Validation Terbaik untuk Gradient Boosting: {grid_search1.best_score_}")

# Model Random Forest 
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(x_train, y_train)
rf_pred = rf_model.predict(x_test)

# Evaluasi Model 
print("Hasil Akuasi Model Random Forest: ", accuracy_score(y_test, rf_pred))
print("Hasil Classification Report Model Random Forest: ", classification_report(y_test, rf_pred))

# Hyperparameter
param_grid2 = {
    "n_estimators": [100, 200, 500],
    "max_depth": [None, 10, 20],
    "max_features": ["sqrt", "log2"],
    "min_samples_split": [2, 5, 10]
}

grid_search2 = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_grid=param_grid2,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)
grid_search2.fit(x_train, y_train)

# evaluasi 
print(f"Hasil Parameter Terbaik: {grid_search2.best_params_}")
print(f"Hasil Akurasi Cross validation Terbaik: {grid_search2.best_score_} ")

# Confusion Matrix tiap model

def plot_confusion_matrix(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, cmap="Blues", fmt="d", cbar=False)
    plt.xlabel("Prediksi Label")
    plt.ylabel("True Label")
    plt.title(f"Confusion Matrix {title}")
    plt.show()
    
# Confusion Matrix Xgboost 
plot_confusion_matrix(y_test, xgb_pred, "Xgboost")

# Confusion Matrix Gradient Boosting 
plot_confusion_matrix(y_test, gb_pred, "Gradient Boosting")

# Confusion Matrix Random Forest 
plot_confusion_matrix(y_test, rf_pred, "Random Forest")

# Tabel Perbandingan Hasil 

result = {
    "Model":["Xgboost", "Gradient Boosting", "Random Forest"],
    "Accuracy":[
        accuracy_score(y_test, xgb_pred),
        accuracy_score(y_test, gb_pred),
        accuracy_score(y_test, rf_pred)
    ],
    "Precision":[
        precision_score(y_test, xgb_pred),
        precision_score(y_test, gb_pred),
        precision_score(y_test, rf_pred)
    ],
    "Recall":[
        recall_score(y_test, xgb_pred),
        recall_score(y_test, gb_pred),
        recall_score(y_test, rf_pred)
    ],
    "F1_score":[
        f1_score(y_test, xgb_pred),
        f1_score(y_test, gb_pred),
        f1_score(y_test, rf_pred)
    ]
}

df_result = pd.DataFrame(result)
print("Hasil Perbandingan Kinerja Model \n")
print(df_result)

if not os.path.exists("images"):
    os.makedirs("images")
    
# Feature Importance

xgb_clf = XGBClassifier(eval_metric="logloss", random_state=42)
xgb_clf.fit(x_train, y_train)
importances_xgb = xgb_clf.feature_importances_

plt.figure(figsize=(8,5))
sns.barplot(x=importances_xgb, y=x.columns)
plt.title("Feature Importance XGBoost")
plt.savefig("images/feature_importance_xgb.png", dpi=300, bbox_inches="tight")
plt.show()

# Feature Importances Gradient Boosting
importances_gb = gb_model.feature_importances_

plt.figure(figsize=(8,5))
sns.barplot(x=importances_gb, y=x.columns)
plt.title("Feature Importance - Gradient Boosting")
plt.savefig("images/feature_importance_gb.png", dpi=300, bbox_inches="tight")
plt.show()

# Random Forest Importances 
importances_rf = rf_model.feature_importances_

plt.figure(figsize=(8,5))
sns.barplot(x=importances_rf, y=x.columns)
plt.title("Feature Importance Random Forest")
plt.savefig("images/feature_importance_rf.png", dpi=300, bbox_inches="tight")
plt.show()

# ROC AUC Curve

plt.figure(figsize=(8,6))
for model, label in [
    (xgb_clf, "XGBoost"),
    (gb_model, "Gradient Boosting"),
    (rf_model, "Random Forest")
]:
    y_prob = model.predict_proba(x_test)[:,1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, label=f"{label} (AUC={auc:.2f})")

plt.plot([0,1],[0,1],'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Perbandingan Model")
plt.legend()
plt.savefig("images/roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()
