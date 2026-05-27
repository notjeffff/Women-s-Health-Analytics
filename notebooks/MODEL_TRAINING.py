# ---- MODEL TRAINING ----

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

#LOAD DATA
data = pd.read_csv("combined_womens_health.csv")

X = data.drop(["RiskLevel", "RiskLevel_Num", "source"], axis=1)
X = pd.get_dummies(X, drop_first=True)
y = data["RiskLevel_Num"]

#TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

#SCALING
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#MODELS
models = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "KNN": KNeighborsClassifier(n_neighbors=7),
    "Decision Tree": DecisionTreeClassifier(max_depth=2, random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "SVM": SVC(C=10, gamma=0.1, kernel='rbf', class_weight='balanced')
}

results = []

#MODEL EVALUATION
for name, model in models.items():

    if name in ["Logistic Regression", "KNN", "SVM"]:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_test, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    results.append([name, acc, prec, rec, f1])

    print("\n===================================")
    print(name)
    print("Accuracy:", round(acc,4))
    print("Macro F1:", round(f1,4))
    print(classification_report(y_test, y_pred))

#COMPARISON TABLE
comparison_df = pd.DataFrame(results, columns=[
    "Model", "Accuracy", "Precision", "Recall", "Macro F1"
])

print("\n===== MODEL COMPARISON TABLE =====")
print(comparison_df)

#BEST MODEL(SVM)
svm_base = SVC(C=10, gamma=0.1, kernel='rbf', class_weight='balanced')
svm_base.fit(X_train_scaled, y_train)
y_pred_base = svm_base.predict(X_test_scaled)

base_acc = accuracy_score(y_test, y_pred_base)
base_prec = precision_score(y_test, y_pred_base, average='macro')
base_rec = recall_score(y_test, y_pred_base, average='macro')
base_f1 = f1_score(y_test, y_pred_base, average='macro')

print("\nSVM BASE RESULTS")
print("Accuracy:", round(base_acc,4))
print("Macro F1:", round(base_f1,4))
print(classification_report(y_test, y_pred_base))

#HYPERTUNING
param_dist = {
    'C': [1, 10, 50],
    'gamma': [0.01, 0.1, 1],
    'kernel': ['rbf', 'poly'],
    'degree': [2, 3]
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

random_search = RandomizedSearchCV(
    SVC(class_weight='balanced'),
    param_distributions=param_dist,
    n_iter=10,
    cv=cv,
    scoring='f1_macro',
    n_jobs=-1,
    random_state=42
)

random_search.fit(X_train_scaled, y_train)

best_svm = random_search.best_estimator_

#TUNED RESULTS
y_pred_tuned = best_svm.predict(X_test_scaled)

tuned_acc = accuracy_score(y_test, y_pred_tuned)
tuned_prec = precision_score(y_test, y_pred_tuned, average='macro')
tuned_rec = recall_score(y_test, y_pred_tuned, average='macro')
tuned_f1 = f1_score(y_test, y_pred_tuned, average='macro')

print("\nSVM TUNED RESULTS")
print("Best Parameters:", random_search.best_params_)
print("Accuracy:", round(tuned_acc,4))
print("Macro F1:", round(tuned_f1,4))
print(classification_report(y_test, y_pred_tuned))

#BEFORE vs AFTER TABLE
def print_model_results(title, y_true, y_pred, best_params=None):
    print("\n" + "="*40)
    print(title)

    if best_params is not None:
        print("Best Parameters:", best_params)

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')

    print("Accuracy:", round(acc,4))
    print("Macro F1:", round(f1,4))
    print(classification_report(y_true, y_pred))

# ----VISUALIZATION----

#LINE PLOT
plt.figure()
plt.plot(tuning_df["Metric"], tuning_df["Before"], marker='o', label="Before Tuning")
plt.plot(tuning_df["Metric"], tuning_df["After"], marker='o', label="After Tuning")
plt.title("SVM Performance Improvement")
plt.legend()
plt.show()

#BAR GRAPH
x = np.arange(len(tuning_df["Metric"]))
width = 0.35

plt.figure()
plt.bar(x - width/2, tuning_df["Before"], width, label="Before")
plt.bar(x + width/2, tuning_df["After"], width, label="After")

plt.xticks(x, tuning_df["Metric"])
plt.title("SVM Performance Comparison")
plt.legend()
plt.show()

#CONFUSION MATRIX
cm = confusion_matrix(y_test, y_pred_tuned)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix - Tuned SVM Model")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
