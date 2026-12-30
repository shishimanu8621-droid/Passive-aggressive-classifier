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
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from dataset import generate_sample_dataset

def train_and_evaluate():
    print("=== Fake News Detection Machine Learning Pipeline ===")

    csv_path = "FakeNewsDetection/fake_or_real_news.csv"
    if not os.path.exists(csv_path):
        print("Generating dataset...")
        df = generate_sample_dataset(csv_path)
    else:
        print(f"Loading dataset from {csv_path}...")
        df = pd.read_csv(csv_path)

    # Fill NaNs if any
    df = df.fillna(' ')

    # Combined feature: Title + Author + Text
    if 'total' not in df.columns:
        df['total'] = df['title'] + ' ' + df.get('author', '') + ' ' + df['text']

    # Map labels (REAL -> 1, FAKE -> 0)
    if 'label' in df.columns:
        # Check format
        if df['label'].dtype == object:
            df['target'] = df['label'].apply(lambda x: 1 if str(x).upper() in ['REAL', 'TRUE', '1'] else 0)
        else:
            df['target'] = df['label']
    elif 'label' not in df.columns and 'target' in df.columns:
        pass
    else:
        raise ValueError("Dataset must have a 'label' column with REAL/FAKE values.")

    X = df['total']
    y = df['target']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"Dataset split: {len(X_train)} training samples, {len(X_test)} testing samples.")

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(stop_words='english', max_df=0.9, min_df=2, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # Initialize Machine Learning Classifiers
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Passive Aggressive": SGDClassifier(loss='hinge', penalty=None, learning_rate='pa1', eta0=1.0, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    # Train Voting Ensemble Classifier
    estimators = [(name.replace(" ", "_"), model) for name, model in models.items()]
    ensemble = VotingClassifier(estimators=estimators, voting='hard')
    models["Ensemble Classifier"] = ensemble

    results = {}
    best_model = None
    best_acc = 0.0

    print("\n--- Model Training & Evaluation ---")
    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
        preds = model.predict(X_test_tfidf)

        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)

        results[name] = {
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "model": model,
            "predictions": preds
        }

        print(f"[{name}] -> Accuracy: {acc*100:.2f}%, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")

        if acc > best_acc:
            best_acc = acc
            best_model_name = name
            best_model = model

    print(f"\nBest Performing Model: {best_model_name} with Accuracy {best_acc*100:.2f}%")

    # Save Vectorizer and Best Model
    joblib.dump(vectorizer, "FakeNewsDetection/vectorizer.pkl")
    joblib.dump(best_model, "FakeNewsDetection/model.pkl")
    print("Saved vectorizer.pkl and model.pkl successfully!")

    # Plot Accuracy Comparison Graph
    plt.figure(figsize=(10, 5))
    model_names = list(results.keys())
    accuracies = [results[m]["Accuracy"] * 100 for m in model_names]

    sns.barplot(x=model_names, y=accuracies, palette="viridis")
    plt.title("Algorithm Accuracy Comparison (%)", fontsize=14, fontweight='bold')
    plt.ylabel("Accuracy (%)")
    plt.ylim(50, 105)
    for i, v in enumerate(accuracies):
        plt.text(i, v + 1, f"{v:.1f}%", ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig("FakeNewsDetection/accuracy_chart.png")
    plt.close()

    # Confusion Matrix for Best Model
    best_preds = results[best_model_name]["predictions"]
    cm = confusion_matrix(y_test, best_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['FAKE', 'REAL'], yticklabels=['FAKE', 'REAL'])
    plt.title(f"Confusion Matrix ({best_model_name})", fontsize=12, fontweight='bold')
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("FakeNewsDetection/confusion_matrix.png")
    plt.close()

    print("Charts generated: accuracy_chart.png & confusion_matrix.png")
    return results

if __name__ == "__main__":
    train_and_evaluate()
