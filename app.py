import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# =========================
# LOAD DATASETS
# =========================

fake = pd.read_csv("Fake.csv")
real = pd.read_csv("True.csv")


# =========================
# ADD LABELS
# =========================

fake["label"] = 0
real["label"] = 1


# =========================
# COMBINE DATASETS
# =========================

data = pd.concat([fake, real])


# =========================
# SHUFFLE DATA
# =========================

data = data.sample(
    frac=1,
    random_state=42
)


# =========================
# FEATURES AND LABELS
# =========================

X = data["text"]

y = data["label"]


# =========================
# TRAIN-TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# TF-IDF VECTORIZATION
# =========================

vectorizer = TfidfVectorizer()

X_train_vectorized = vectorizer.fit_transform(
    X_train
)

X_test_vectorized = vectorizer.transform(
    X_test
)


# =========================
# TRAIN MODEL
# =========================

model = LogisticRegression()

model.fit(
    X_train_vectorized,
    y_train
)


# =========================
# TEST MODEL
# =========================

predictions = model.predict(
    X_test_vectorized
)

accuracy = accuracy_score(
    y_test,
    predictions
)


# =========================
# RESULTS
# =========================

print()

print("Training Complete!")

print()

print("Model Accuracy:", accuracy)

import joblib

joblib.dump(
    model,
    "fake_news_model.pkl"
)

joblib.dump(
    vectorizer,
    "vectorizer.pkl"
)

print("Model saved successfully!")
print(fake.iloc[0]["text"])
