# eval_model.py
import time
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def load_data():
    fake = pd.read_csv("Fake.csv")
    true = pd.read_csv("True.csv")
    # ensure label scheme: 1 = real, 0 = fake (same as your app)
    fake["label"] = 0
    true["label"] = 1
    df = pd.concat([true[["title","text","label"]], fake[["title","text","label"]]], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    # create a single text field
    df["content"] = (df["title"].fillna("") + ". " + df["text"].fillna("")).astype(str)
    return df

def train_and_report(df):
    X = df["content"]
    y = df["label"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    print("Train size:", X_train.shape[0], "| Test size:", X_test.shape[0])
    print("Class distribution in full data:\n", df["label"].value_counts().to_string())
    print("Class distribution in train:\n", pd.Series(y_train).value_counts().to_string())
    print("Class distribution in test:\n", pd.Series(y_test).value_counts().to_string())

    # TF-IDF
    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7, min_df=2)
    t0 = time.time()
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    t1 = time.time()
    print(f"\nVectorization time: {t1-t0:.2f}s")
    print("TF-IDF shape:", X_train_tfidf.shape)

    # Train logistic regression
    model = LogisticRegression(max_iter=1000, solver="liblinear")
    t0 = time.time()
    model.fit(X_train_tfidf, y_train)
    t1 = time.time()
    print(f"Training time: {t1-t0:.2f}s")

    # Predict
    y_pred = model.predict(X_test_tfidf)
    y_proba = model.predict_proba(X_test_tfidf)[:,1]

    print("\n=== EVALUATION ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))
    print("\nConfusion Matrix (rows=true labels, cols=pred):\n", confusion_matrix(y_test, y_pred))

    # Baseline: majority-class predictor
    majority_label = y_train.value_counts().idxmax()
    baseline_acc = (y_test == majority_label).mean()
    print(f"\nMajority class in train = {majority_label}, Baseline accuracy if always predict majority = {baseline_acc:.4f}")

    # Top features for each class
    try:
        feature_names = np.array(vectorizer.get_feature_names_out())
        coefs = model.coef_[0]
        top_pos_idx = np.argsort(coefs)[-20:][::-1]  # features pushing toward class 1 (real)
        top_neg_idx = np.argsort(coefs)[:20]         # features pushing toward class 0 (fake)
        print("\nTop features → REAL (class=1):")
        print(", ".join(feature_names[top_pos_idx][:20]))
        print("\nTop features → FAKE (class=0):")
        print(", ".join(feature_names[top_neg_idx][:20]))
    except Exception as e:
        print("Could not print top features:", e)

    # Show some sample test predictions (first 15)
    print("\nSample test predictions (first 15):")
    for i in range(min(15, X_test.shape[0])):
        print("----")
        print("Text (short):", X_test.iloc[i][:200].replace("\n"," "))
        print("True label:", int(y_test.iloc[i]), "| Pred:", int(y_pred[i]), "| Prob_real:", float(y_proba[i]))

if __name__ == "__main__":
    df = load_data()
    train_and_report(df)