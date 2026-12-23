import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

import matplotlib.pyplot as plt
import seaborn as sns


# =====================================
# STEP 1: LOAD DATASETS
# =====================================

print("Loading Fake and True datasets...")

fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

print("Fake dataset:", fake.shape)
print("True dataset:", true.shape)


# =====================================
# STEP 2: CREATE LABELS
# =====================================

# 0 = Fake News
# 1 = Real News

fake["label"] = 0
true["label"] = 1


# =====================================
# STEP 3: COMBINE DATASETS
# =====================================

data = pd.concat([fake, true], ignore_index=True)

# Combine title and text if both exist
if "title" in data.columns and "text" in data.columns:
    data["content"] = (
        data["title"].fillna("").astype(str)
        + " "
        + data["text"].fillna("").astype(str)
    )

elif "text" in data.columns:
    data["content"] = data["text"].fillna("").astype(str)

elif "title" in data.columns:
    data["content"] = data["title"].fillna("").astype(str)

else:
    raise ValueError(
        "CSV files must contain either a 'text' or 'title' column."
    )


# Remove empty records
data = data.dropna(subset=["content"])
data["content"] = data["content"].astype(str).str.strip()
data = data[data["content"] != ""]

# Remove duplicate articles
data = data.drop_duplicates(subset=["content"])

print("\nCombined dataset:", data.shape)
print("\nDataset distribution:")
print(data["label"].value_counts())


# =====================================
# STEP 4: PREPARE INPUT AND OUTPUT
# =====================================

X = data["content"]
y = data["label"]


# =====================================
# STEP 5: SPLIT DATASET
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# =====================================
# STEP 6: TEXT VECTORIZATION
# =====================================

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7,
    max_features=50000
)

X_train_tfidf = vectorizer.fit_transform(X_train)

X_test_tfidf = vectorizer.transform(X_test)


# =====================================
# STEP 7: TRAIN MACHINE LEARNING MODEL
# =====================================

print("\nTraining Logistic Regression model...")

model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

print("Model training completed!")


# =====================================
# STEP 8: PREDICTION
# =====================================

y_pred = model.predict(X_test_tfidf)


# =====================================
# STEP 9: PERFORMANCE METRICS
# =====================================

accuracy = accuracy_score(y_test, y_pred)

# Fake news is class 0
precision = precision_score(
    y_test, y_pred, pos_label=0, zero_division=0
)

recall = recall_score(
    y_test, y_pred, pos_label=0, zero_division=0
)

f1 = f1_score(
    y_test, y_pred, pos_label=0, zero_division=0
)


print("\n================================")
print("       MODEL PERFORMANCE")
print("================================")

print(f"Accuracy  : {accuracy * 100:.2f}%")
print(f"Precision : {precision * 100:.2f}%")
print(f"Recall    : {recall * 100:.2f}%")
print(f"F1 Score  : {f1 * 100:.2f}%")


# =====================================
# STEP 10: CLASSIFICATION REPORT
# =====================================

print("\nClassification Report:\n")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Fake News", "Real News"],
        zero_division=0
    )
)


# =====================================
# STEP 11: CONFUSION MATRIX
# =====================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Fake News", "Real News"],
    yticklabels=["Fake News", "Real News"]
)

plt.xlabel("Predicted Result")
plt.ylabel("Actual Result")
plt.title("Fake News Detection - Confusion Matrix")

plt.tight_layout()
plt.show()


# =====================================
# STEP 12: SAVE TRAINED MODEL
# =====================================

import joblib

joblib.dump(model, "models/fake_news_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("\nModel saved successfully!")
print("Testing completed!")