from sklearn.ensemble import RandomForestClassifier

import re
import string

def clean_text(text):
    # Lowercase
    text = text.lower()
    # Remove URLs
    text = re.sub(r'http\S+', '', text)
    # Remove numbers
    text = re.sub(r'\d+', '', text)
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def train_and_save():
    print("Loading dataset...")

    # Load dataset
    df_fake = pd.read_csv("Fake.csv")
    df_true = pd.read_csv("True.csv")

    df_fake["label"] = 0  # 0 = Fake
    df_true["label"] = 1  # 1 = Real

    df = pd.concat([df_fake, df_true], axis=0)

    # Features and labels
    X = df["text"]
    y = df["label"]

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Apply cleaning
    X = df["text"].apply(clean_text)
    y = df["label"]

    # TF-IDF Vectorization
    vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    # 🔥 Random Forest Model
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train_tfidf, y_train)

    # Evaluation
    y_pred = model.predict(X_test_tfidf)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Test Accuracy: {acc:.2f}")

    # Save model and vectorizer
    joblib.dump(model, "model.joblib")
    joblib.dump(vectorizer, "vectorizer.joblib")

    # Save a report
    with open("model_report.txt", "w", encoding="utf-8") as f:
        f.write(f"Test Accuracy: {acc}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    print("✅ Model and vectorizer saved successfully!")