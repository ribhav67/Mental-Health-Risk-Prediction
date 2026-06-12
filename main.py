import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.metrics import roc_curve, auc, RocCurveDisplay
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import label_binarize
import os

# testing feature branch

print("\n===== DATASET 1 =====\n")
#loading the dataset
df = pd.read_csv("data/Global Mental Health Dataset 2025.csv")

print(df.head())
print(df.columns)
#adding the risk level column

#diff testing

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
X = df.drop(["risk_level", "Days_of_Treatment", "Treatment_Therapy", "Treatment_Medication"], axis=1)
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
print(classification_report(y_test, y_pred_lr))

print("Random Forest Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))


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

# ===== ONE-VS-REST ROC CURVES =====
y_test_bin = label_binarize(y_test, classes=[0, 1, 2])
y_score = rf.predict_proba(X_test)

plt.figure(figsize=(10, 8))
colors = ['blue', 'red', 'green']
class_names = ['Low Risk (0)', 'Medium Risk (1)', 'High Risk (2)']

for i in range(3):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=colors[i], lw=2, label=f'{class_names[i]} AUC = {roc_auc:.2f}')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Dataset 1 - One-vs-Rest ROC Curves')
plt.legend(loc="lower right")
plt.savefig('outputs/ds1/roc_curve_multiclass.png')
plt.close()
print("One-vs-Rest ROC Curve saved for Dataset 1")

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
print(classification_report(y2_test, y2_pred_lr))

print("Random Forest Accuracy:", accuracy_score(y2_test, y2_pred_rf))
print(classification_report(y2_test, y2_pred_rf))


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
#creating target variable
def get_risk(row):
    if row["Self_Reported_Stress_Level"] >= 7 or row["Sleep_Hours_Per_Night"] < 5:
        return 2
    elif row["Self_Reported_Stress_Level"] >= 4:
        return 1
    else:
        return 0

df3["risk_level"] = df3.apply(get_risk, axis=1)
#dropping columns to prevent leakage

#handle missing columns

df3.fillna(df3.mean(numeric_only=True), inplace=True)

for col in df3.select_dtypes(include=["object", "string"]).columns:
    df3[col] = df3[col].fillna(df3[col].mode()[0])

#convert categorical binary features to binary if that makes sense
df3["Meditation_Practice"] = df3["Meditation_Practice"].map({"Yes": 1, "No": 0})
df3["Has_Chronic_Condition"] = df3["Has_Chronic_Condition"].map({"Yes": 1, "No": 0})
#one hot encode the rest?
df3 = pd.get_dummies(
    df3,
    columns=["Gender", "Occupation", "Exercise_Frequency", "Caffeine_Intake_Daily", "BMI_Category"],
    drop_first=True
)

#define a and y
X3 = df3.drop("risk_level", axis=1)
y3 = df3["risk_level"]

#check class distribution
print(y3.value_counts(normalize=True))

#train test split
X3_train, X3_test, y3_train, y3_test = train_test_split(
    X3, y3, test_size=0.2, random_state=42
)

#apply smote over here if needed

#scale
scaler3 = StandardScaler()

X3_train = scaler3.fit_transform(X3_train)
X3_test = scaler3.transform(X3_test)

#train
lr.fit(X3_train, y3_train)
y3_pred_lr = lr.predict(X3_test)

rf.fit(X3_train, y3_train)
y3_pred_rf = rf.predict(X3_test)
y3_proba_rf = rf.predict_proba(X3_test)

#evaluate
print("Logistic Regression Accuracy:", accuracy_score(y3_test, y3_pred_lr))
print(classification_report(y3_test, y3_pred_lr))

print("Random Forest Accuracy:", accuracy_score(y3_test, y3_pred_rf))
print(classification_report(y3_test, y3_pred_rf))


os.makedirs("outputs/ds3", exist_ok=True)

cm = confusion_matrix(y3_test, y3_pred_rf)
ConfusionMatrixDisplay(cm).plot()
plt.title("Dataset 3 - Confusion Matrix")
plt.savefig("outputs/ds3/confusion_matrix.png")
plt.close()

fi = pd.Series(rf.feature_importances_, index=X3.columns).sort_values(ascending=False)

plt.figure()
fi.head(10).plot(kind="bar")
plt.title("Dataset 3 - Feature Importance")
plt.savefig("outputs/ds3/feature_importance.png")
plt.close()


#feature importance
feature_importance3 = pd.Series(rf.feature_importances_, index=X3.columns)
feature_importance3 = feature_importance3.sort_values(ascending=False)

print(feature_importance3.head(10))

# ===== ONE-VS-REST ROC CURVES =====
y3_test_bin = label_binarize(y3_test, classes=[0, 1, 2])
y3_score = rf.predict_proba(X3_test)

plt.figure(figsize=(10, 8))
colors = ['blue', 'red', 'green']
class_names = ['Low Risk (0)', 'Medium Risk (1)', 'High Risk (2)']

for i in range(3):
    fpr, tpr, _ = roc_curve(y3_test_bin[:, i], y3_score[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, color=colors[i], lw=2, label=f'{class_names[i]} AUC = {roc_auc:.2f}')

plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Dataset 3 - One-vs-Rest ROC Curves')
plt.legend(loc="lower right")
plt.savefig('outputs/ds3/roc_curve_multiclass.png')
plt.close()
print("One-vs-Rest ROC Curve saved for Dataset 3")

import joblib

joblib.dump(rf, "models/model.pkl")
joblib.dump(scaler3, "models/scaler.pkl")