import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

DATA_PATH = os.path.join(os.path.dirname(__file__), "wel_fake.csv")
OUT_DIR = os.path.dirname(__file__)


def main():
    df = pd.read_csv(DATA_PATH)

    # Drop duplicates and empty rows
    before = len(df)
    df = df.drop_duplicates(subset=["title", "text"])
    df = df.dropna(subset=["title", "text"])
    df = df[(df["title"].astype(str).str.strip() != "") | (df["text"].astype(str).str.strip() != "")]
    df = df.reset_index(drop=True)
    print(f"Rows before cleanup: {before}, after cleanup: {len(df)}")

    # Combined feature: title + text
    df["total"] = df["title"].fillna("") + " " + df["text"].fillna("")

    # label: 0 = FAKE, 1 = REAL (from WELFake ClassLabel names=['fake', 'real'])
    df["target"] = df["label"].astype(int)

    X = df["total"]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.9, min_df=2, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Models to compare
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Multinomial Naive Bayes": MultinomialNB(),
        "SGD Classifier": SGDClassifier(loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0, random_state=42),
    }

    results = {}
    best_model = None
    best_acc = 0.0
    best_name = ""

    print("\n--- Model Comparison ---")
    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
        preds = model.predict(X_test_tfidf)

        acc = accuracy_score(y_test, preds)
        cm = confusion_matrix(y_test, preds)
        report = classification_report(y_test, preds, target_names=["FAKE", "REAL"], zero_division=0)

        results[name] = {
            "Accuracy": acc,
            "ConfusionMatrix": cm,
            "model": model,
            "predictions": preds,
        }

        print(f"\n[{name}] Accuracy: {acc*100:.2f}%")
        print("Confusion matrix (rows=true, cols=pred; labels=[FAKE, REAL]):")
        print(cm)
        print(report)

        if acc > best_acc:
            best_acc = acc
            best_name = name
            best_model = model

    print(f"\n>>> Best model: {best_name} with Accuracy {best_acc*100:.2f}%")

    # Save vectorizer and best model
    joblib.dump(vectorizer, os.path.join(OUT_DIR, "vectorizer.pkl"))
    joblib.dump(best_model, os.path.join(OUT_DIR, "model.pkl"))
    print("Saved vectorizer.pkl and model.pkl")

    # Plot confusion matrix for best model
    best_cm = results[best_name]["ConfusionMatrix"]
    plt.figure(figsize=(6, 5))
    sns.heatmap(best_cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["FAKE", "REAL"], yticklabels=["FAKE", "REAL"])
    plt.title(f"Confusion Matrix ({best_name})", fontsize=12, fontweight="bold")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "confusion_matrix.png"))
    plt.close()
    print("Saved confusion_matrix.png")


if __name__ == "__main__":
    main()
