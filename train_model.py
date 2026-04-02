import pandas as pd
import numpy as np
import pickle, json
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv("students.csv")

features = ["video_completion","quiz_avg","login_freq","assignment_rate","forum_posts","attendance","time_on_platform"]
X = df[features]
y = df["engagement"]

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

model = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=5, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
cv     = cross_val_score(model, X, y_enc, cv=5, scoring="accuracy")
cm     = confusion_matrix(y_test, y_pred).tolist()
report = classification_report(y_test, y_pred, target_names=le.classes_, output_dict=True)

importances = dict(zip(features, [round(float(v),4) for v in model.feature_importances_]))

results = {
    "accuracy":        round(float(acc), 4),
    "cv_mean":         round(float(cv.mean()), 4),
    "cv_std":          round(float(cv.std()), 4),
    "classes":         list(le.classes_),
    "confusion_matrix": cm,
    "report":          report,
    "feature_importance": importances,
    "n_total":         len(df),
    "class_counts":    df["engagement"].value_counts().to_dict()
}

with open("model.pkl", "wb") as f:
    pickle.dump({"model": model, "encoder": le, "features": features}, f)

with open("results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nAccuracy : {acc:.2%}")
print(f"CV Score : {cv.mean():.2%} (+/- {cv.std():.2%})")
print(f"\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))
print("Model saved: model.pkl")
print("Results saved: results.json")
