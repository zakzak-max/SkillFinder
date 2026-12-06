"""SkillFinder - training script (v3).

Run from the SkillFinder folder:   python train_model.py
Reads dataset/internship_data.csv, removes generic "skills" that leak the label,
trains KNN and Naive Bayes, evaluates with repeated stratified CV, and saves
everything the web app needs into model/ and dataset/.
"""
import os
from collections import Counter

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import (RepeatedStratifiedKFold, cross_val_score,
                                     train_test_split)
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MultiLabelBinarizer

DATA_PATH = "dataset/internship_data.csv"
CLEAN_PATH = "dataset/internship_clean.csv"

# Names of fields/activities rather than real skills; they leak the label.
GENERIC = {"Programming", "Web Development", "Software Development",
           "Documentation", "Implementation", "Content Management",
           "Hardware Maintenance", "Mobile Development"}
MIN_SKILL_COUNT = 2   # skills seen fewer times are hidden from the UI
MIN_SKILLS_PER_ROW = 2

os.makedirs("model", exist_ok=True)

# 1) Load + clean ------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
print("Rows:", len(df))
print(df["Internship_Field"].value_counts(), "\n")


def to_list(s):
    return [x.strip() for x in str(s).split(",")
            if x.strip() and x.strip() not in GENERIC]


df["skill_list"] = df["Required_Skills"].apply(to_list)
df = df[df["skill_list"].str.len() >= MIN_SKILLS_PER_ROW].reset_index(drop=True)
print("Rows after cleaning:", len(df), "\n")

# Save the cleaned table so app.py uses exactly the same skills as the model
clean = df.copy()
clean["Required_Skills"] = clean["skill_list"].apply(", ".join)
clean.drop(columns="skill_list").to_csv(CLEAN_PATH, index=False)

# 2) Features (multi-hot) ----------------------------------------------------
mlb = MultiLabelBinarizer()
X = mlb.fit_transform(df["skill_list"])
y = df["Internship_Field"]
print("Number of distinct skills:", len(mlb.classes_), "\n")

# Leakage check: identical skill sets across rows
dups = df["skill_list"].apply(lambda l: tuple(sorted(l))).duplicated(keep=False).sum()
print(f"Rows sharing an identical skill set with another row: {dups}\n")

# 3) Single 80/20 split (only for the confusion matrix) ---------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

models = {
    "Baseline (most frequent)": DummyClassifier(strategy="most_frequent"),
    "KNN (k=3, cosine)": KNeighborsClassifier(n_neighbors=3, metric="cosine",
                                              algorithm="brute"),
    "Naive Bayes (Bernoulli)": BernoulliNB(),
}

# 4) Repeated stratified CV: 5 folds x 10 repeats ----------------------------
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=42)
labels = sorted(y.unique())
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    acc = accuracy_score(y_test, pred)
    cv_acc = cross_val_score(model, X, y, cv=rskf, scoring="accuracy")
    cv_f1 = cross_val_score(model, X, y, cv=rskf, scoring="f1_macro")
    results[name] = (cv_acc.mean(), cv_f1.mean())
    print("=" * 60)
    print(name)
    print(f"Test accuracy (n={len(y_test)}) :", round(acc, 3))
    print("Repeated CV accuracy :", round(cv_acc.mean(), 3), "+/-", round(cv_acc.std(), 3))
    print("Repeated CV macro-F1 :", round(cv_f1.mean(), 3))
    print("Confusion matrix (rows=true, cols=predicted):", labels)
    print(confusion_matrix(y_test, pred, labels=labels))
    print(classification_report(y_test, pred, zero_division=0))

# 5) Pick best (not the baseline) by macro-F1, retrain on ALL data, save -----
candidates = {n: r for n, r in results.items() if not n.startswith("Baseline")}
best_name = max(candidates, key=lambda n: candidates[n][1])
print("Best model by CV macro-F1:", best_name)
best_model = models[best_name]
best_model.fit(X, y)

# TF-IDF so common skills (Git, SQL) weigh less when ranking places
tfidf = TfidfTransformer().fit(X)

# Skills shown in the UI (seen >= MIN_SKILL_COUNT times)
cnt = Counter(s for lst in df["skill_list"] for s in lst)
ui_skills = sorted(s for s, c in cnt.items() if c >= MIN_SKILL_COUNT)
print("Skills shown in UI:", len(ui_skills))

joblib.dump(best_model, "model/skillfinder_model.joblib")
joblib.dump(mlb, "model/skill_encoder.joblib")
joblib.dump(tfidf, "model/tfidf.joblib")
joblib.dump(ui_skills, "model/ui_skills.joblib")
print("Saved model, encoder, tfidf, ui_skills into model/ and", CLEAN_PATH)