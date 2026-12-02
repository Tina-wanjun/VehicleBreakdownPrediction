# ==========================================
# VEHICLE BREAKDOWN PREDICTION PROJECT
# Layer 4 - Machine Learning Modeling
# Professional Version
# 5-Fold Cross Validation + GridSearchCV
# ==========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    cross_val_score,
    GridSearchCV
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. LOAD DATA
# ==========================================

print("\n==========================================")
print("LOADING DATA")
print("==========================================")

df = pd.read_csv(
    "Database/dataset_vehicle_breakdown_feature_engineered.csv"
)
print("Dataset Shape:", df.shape)

# ==========================================
# 2. REMOVE NON-PREDICTIVE COLUMNS
# ==========================================

columns_to_drop = []

for col in ["VEHICLE_ID", "SERVICE_DATE"]:
    if col in df.columns:
        columns_to_drop.append(col)

df.drop(columns=columns_to_drop, inplace=True)

print("\nRemoved Columns:")
print(columns_to_drop)

# ==========================================
# 3. FEATURES AND TARGET
# ==========================================

TARGET = "BREAKDOWN_NEXT_30_DAYS"

X = df.drop(TARGET, axis=1)
y = df[TARGET]

print("\nTarget Variable:", TARGET)
print("Number of Features:", X.shape[1])

# ==========================================
# 4. TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records :", len(X_test))

# ==========================================
# 5. RANDOM FOREST HYPERPARAMETER TUNING
# ==========================================

print("\n==========================================")
print("RANDOM FOREST HYPERPARAMETER TUNING")
print("==========================================")

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=-1
)

param_grid = {
    "n_estimators": [100, 200, 300],
    "max_depth": [5, 10, 15],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

grid_search = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(
    X_train,
    y_train
)

print("\nBest Parameters:")
print(grid_search.best_params_)

print("Best CV ROC-AUC:",
      round(grid_search.best_score_, 4))

best_rf = grid_search.best_estimator_

# ==========================================
# 6. MODEL DEFINITIONS
# ==========================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        class_weight="balanced",
        random_state=42
    ),

    "Tuned Random Forest": best_rf
}

# ==========================================
# 7. CROSS VALIDATION & MODEL EVALUATION
# ==========================================

results = []

print("\n==========================================")
print("5-FOLD CROSS VALIDATION")
print("==========================================")

for name, model in models.items():

    print(f"\n{name}")
    print("-" * 40)

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1
    )

    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    print("CV Scores:")
    print(cv_scores)

    print("Mean ROC-AUC:", round(cv_mean, 4))
    print("STD ROC-AUC :", round(cv_std, 4))

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = y_pred

    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_prob
    )

    print("\nTest Results")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))
    print("ROC-AUC  :", round(roc_auc, 4))

    results.append([
        name,
        cv_mean,
        cv_std,
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ])

# ==========================================
# 8. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(
    results,
    columns=[
        "Model",
        "CV_Mean_AUC",
        "CV_STD_AUC",
        "Test_Accuracy",
        "Test_Precision",
        "Test_Recall",
        "Test_F1",
        "Test_ROC_AUC"
    ]
)

print("\n==========================================")
print("MODEL COMPARISON")
print("==========================================")

print(results_df)

results_df.to_csv(
    "model_comparison_results.csv",
    index=False
)

# ==========================================
# 9. BEST MODEL SELECTION
# ==========================================

best_row = results_df.sort_values(
    by="CV_Mean_AUC",
    ascending=False
).iloc[0]

best_model_name = best_row["Model"]

best_model = models[best_model_name]

print("\n==========================================")
print("BEST MODEL")
print("==========================================")

print("Selected Model:", best_model_name)

print("CV Mean AUC:",
      round(best_row["CV_Mean_AUC"], 4))

# ==========================================
# 10. CLASSIFICATION REPORT
# ==========================================

y_pred = best_model.predict(X_test)

print("\n==========================================")
print("CLASSIFICATION REPORT")
print("==========================================")

print(
    classification_report(
        y_test,
        y_pred
    )
)

# ==========================================
# 11. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n==========================================")
print("CONFUSION MATRIX")
print("==========================================")

print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nTrue Negative :", tn)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Positive :", tp)

# ==========================================
# 12. FEATURE IMPORTANCE
# ==========================================

if best_model_name == "Tuned Random Forest":

    importance_df = pd.DataFrame({
        "Feature": X.columns,
        "Importance": best_model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n==========================================")
    print("TOP 10 FEATURES")
    print("==========================================")

    print(
        importance_df.head(10)
    )

    importance_df.to_csv(
        "feature_importance.csv",
        index=False
    )

# ==========================================
# 13. SAVE SUMMARY
# ==========================================

summary_df = pd.DataFrame({
    "Best_Model": [best_model_name],
    "CV_Mean_AUC": [best_row["CV_Mean_AUC"]],
    "CV_STD_AUC": [best_row["CV_STD_AUC"]]
})

summary_df.to_csv(
    "best_model_summary.csv",
    index=False
)

# ==========================================
# COMPLETE
# ==========================================

print("\n==========================================")
print("FILES GENERATED")
print("==========================================")

print("model_comparison_results.csv")
print("best_model_summary.csv")

if best_model_name == "Tuned Random Forest":
    print("feature_importance.csv")

print("\nLayer 4 Complete Successfully.")