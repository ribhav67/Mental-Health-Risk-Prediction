import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc, RocCurveDisplay
from sklearn.metrics import precision_recall_curve
import os


print("\n===== DATASET 1 =====\n")
#loading the dataset
df = pd.read_csv("data/Global Mental Health Dataset 2025.csv")

print(df.head())
print(df.columns)
#adding the risk level column
def get_risk(row):
    if row["Depression_Score"] >= 15 or row["Anxiety_Score"] >= 15:
        return 2
    elif row["Depression_Score"] >= 5 or row["Anxiety_Score"] >= 5:
        return 1
    else:
        return 0

df["risk_level"] = df.apply(get_risk, axis=1)
#deleting useless columns
df.drop(columns=["Patient_ID", "Outcome"], inplace=True)
#filling in missing values
# Fill numeric columns
df.fillna(df.mean(numeric_only=True), inplace=True)

# Fill categorical columns (SAFE METHOD)
for col in df.select_dtypes(include=["object", "string"]).columns:
    df[col] = df[col].fillna(df[col].mode()[0])

#encoding data
# Binary
df["Chronic_Illness"] = df["Chronic_Illness"].map({"Yes": 1, "No": 0})
df["Mental_Health_History"] = df["Mental_Health_History"].map({"Yes": 1, "No": 0})

# Ordinal
df["Stress_Level"] = df["Stress_Level"].map({
    "Low": 0, "Medium": 1, "High": 2, "Severe": 3
})

df["Physical_Activity"] = df["Physical_Activity"].map({
    "None": 0, "Low": 1, "Moderate": 2, "High": 3
})

# One-hot
df = pd.get_dummies(df, columns=["Gender", "Country", "Treatment", "Work_Status"], drop_first=True)

#splitting features and targets
X = df.drop(["risk_level", "Depression_Score", "Anxiety_Score", "Days_of_Treatment", "Treatment_Therapy", "Treatment_Medication"], axis=1)
print(X.columns)
y = df["risk_level"]
print(y.value_counts(normalize=True))

#train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
#smote
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)

X_train, y_train = smote.fit_resample(X_train, y_train)

#scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print(df.isnull().sum())

#training models
# Logistic Regression
lr = LogisticRegression(max_iter=1000, class_weight="balanced")
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)


#evaluation
print("Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr, zero_division=0))

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf, zero_division=0))


os.makedirs("outputs/ds1", exist_ok=True)

cm = confusion_matrix(y_test, y_pred_rf)
ConfusionMatrixDisplay(cm).plot()
plt.title("Dataset 1 - Confusion Matrix")
plt.savefig("outputs/ds1/confusion_matrix.png")
plt.close()

fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

plt.figure()
fi.head(10).plot(kind="bar")
plt.title("Dataset 1 - Feature Importance")
plt.savefig("outputs/ds1/feature_importance.png")
plt.close()


#feature importance
feature_importance = pd.Series(rf.feature_importances_, index=X.columns)
feature_importance = feature_importance.sort_values(ascending=False)

print("\nTop Features:")
print(feature_importance.head(10))

print("\n===== DATASET 2 =====\n")
#load new dataset
df2 = pd.read_csv("data/mental_health_risk_prediction.csv")

print(df2.head())
print(df2.columns)
print(df2.info())
#define target
df2["mental_risk"] = df2["mental_risk"].str.lower().str.strip()

df2["mental_risk"] = df2["mental_risk"].map({"yes": 1, "no": 0})

print(df2["mental_risk"].unique())

print(df2["mental_risk"].isnull().sum())
#drop useless columns
df2.drop(columns=["user_id"], inplace=True)
#handle missing values
df2.fillna(df2.mean(numeric_only=True), inplace=True)
#define x and y
X2 = df2.drop("mental_risk", axis=1)
y2 = df2["mental_risk"]
#check imbalances
print(y2.value_counts(normalize=True))
#split
X2_train, X2_test, y2_train, y2_test = train_test_split(
    X2, y2, test_size=0.2, random_state=42
)

#insert smote here if imbalanced

#scaling
scaler2 = StandardScaler()

X2_train = scaler2.fit_transform(X2_train)
X2_test = scaler2.transform(X2_test)

#training models
# Logistic Regression
lr = LogisticRegression(max_iter=1000, class_weight="balanced")
lr.fit(X2_train, y2_train)
y2_pred_lr = lr.predict(X2_test)

# Random Forest
rf = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)
rf.fit(X2_train, y2_train)
y2_pred_rf = rf.predict(X2_test)
y2_proba_rf = rf.predict_proba(X2_test)



#cross validation
from sklearn.model_selection import cross_val_score

scores = cross_val_score(rf, X2, y2, cv=5)

print("Cross-validation scores:", scores)
print("Mean accuracy:", scores.mean())

#evaluation
print("Logistic Regression Accuracy:", accuracy_score(y2_test, y2_pred_lr))
print(classification_report(y2_test, y2_pred_lr, zero_division=0))

print("Random Forest Accuracy:", accuracy_score(y2_test, y2_pred_rf))
print(classification_report(y2_test, y2_pred_rf, zero_division=0))


# ===== CREATE FOLDER =====
os.makedirs("outputs/ds2", exist_ok=True)

# ===== CONFUSION MATRIX =====
cm = confusion_matrix(y2_test, y2_pred_rf)
ConfusionMatrixDisplay(cm).plot()
plt.title("Dataset 2 - Confusion Matrix")
plt.savefig("outputs/ds2/confusion_matrix.png")
plt.close()

# ===== ROC CURVE =====
fpr, tpr, _ = roc_curve(y2_test, y2_proba_rf[:, 1])
roc_auc = auc(fpr, tpr)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Dataset 2 - ROC Curve")
plt.legend()
plt.savefig("outputs/ds2/roc_curve.png")
plt.close()

# ===== PRECISION-RECALL =====
precision, recall, _ = precision_recall_curve(y2_test, y2_proba_rf[:, 1])

plt.figure()
plt.plot(recall, precision)
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Dataset 2 - Precision-Recall Curve")
plt.savefig("outputs/ds2/precision_recall_curve.png")
plt.close()

# ===== FEATURE IMPORTANCE =====
import pandas as pd
fi = pd.Series(rf.feature_importances_, index=X2.columns).sort_values(ascending=False)

plt.figure()
fi.head(10).plot(kind="bar")
plt.title("Dataset 2 - Feature Importance")
plt.savefig("outputs/ds2/feature_importance.png")
plt.close()


#feature importance
feature_importance = pd.Series(rf.feature_importances_, index=X2.columns)
feature_importance = feature_importance.sort_values(ascending=False)

print("\nTop Features:")
print(feature_importance.head(10))



print("\n===== DATASET 3 =====\n")
#load 3rd dataset
df3 = pd.read_csv("data/mental_health_lifestyle_survey_2024.csv")

print(df3.head())
print(df3.columns)
print(df3.info())

# Creating a target variable (weakly supervised)
def get_risk_ds3(row):
    if row["Self_Reported_Stress_Level"] >= 7 or row["Sleep_Hours_Per_Night"] < 5:
        return 2
    elif row["Self_Reported_Stress_Level"] >= 4:
        return 1
    else:
        return 0

df3["risk_level"] = df3.apply(get_risk_ds3, axis=1)

# Drop target-definition columns to avoid leakage
df3_model = df3.drop(columns=["Self_Reported_Stress_Level", "Sleep_Hours_Per_Night"])

X3 = df3_model.drop("risk_level", axis=1)
y3 = df3_model["risk_level"]

print(y3.value_counts(normalize=True))

numeric_features = ["Age", "Daily_Screen_Time_Hours", "Social_Interactions_Per_Week"]
categorical_features = [c for c in X3.columns if c not in numeric_features]

X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3, y3, test_size=0.2, random_state=42, stratify=y3
)

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

rf_pipeline = Pipeline(
    steps=[
        ("preprocess", preprocess),
        (
            "rf",
            RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
            ),
        ),
    ]
)

param_distributions = {
    "rf__n_estimators": [200, 400, 600, 800],
    "rf__max_depth": [None, 5, 10, 15, 20, 30],
    "rf__min_samples_split": [2, 5, 10],
    "rf__min_samples_leaf": [1, 2, 4],
    "rf__max_features": ["sqrt", "log2", 0.5, None],
    "rf__bootstrap": [True, False],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

search = RandomizedSearchCV(
    rf_pipeline,
    param_distributions=param_distributions,
    n_iter=30,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1,
    random_state=42,
    verbose=1,
)

search.fit(X3_train, y3_train)

best_model = search.best_estimator_
y3_pred = best_model.predict(X3_test)

print("Tuned Random Forest best params:", search.best_params_)
print("Tuned Random Forest best CV f1_macro:", search.best_score_)
print("Tuned Random Forest Accuracy:", accuracy_score(y3_test, y3_pred))
print(classification_report(y3_test, y3_pred, zero_division=0))

os.makedirs("outputs/ds3", exist_ok=True)

cm = confusion_matrix(y3_test, y3_pred)
ConfusionMatrixDisplay(cm).plot()
plt.title("Dataset 3 - Confusion Matrix (Tuned RF)")
plt.savefig("outputs/ds3/confusion_matrix.png")
plt.close()

try:
    feature_names = best_model.named_steps["preprocess"].get_feature_names_out()
    importances = best_model.named_steps["rf"].feature_importances_
    fi = pd.Series(importances, index=feature_names).sort_values(ascending=False)

    plt.figure()
    fi.head(10).plot(kind="bar")
    plt.title("Dataset 3 - Feature Importance (Tuned RF)")
    plt.savefig("outputs/ds3/feature_importance.png")
    plt.close()

    print(fi.head(10))
except Exception as e:
    print("Could not compute feature importances for Dataset 3:", e)

import joblib
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, "models/model.pkl")