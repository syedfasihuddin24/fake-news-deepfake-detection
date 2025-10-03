import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import joblib
from sklearn.model_selection import train_test_split

# -------------------------------
# Load dataset
# -------------------------------
# Replace with your Kaggle dataset paths
true_news = pd.read_csv("True.csv")
fake_news = pd.read_csv("Fake.csv")

true_news["label"] = 0  # 0 = real
fake_news["label"] = 1  # 1 = fake

df = pd.concat([true_news, fake_news])

# -------------------------------
# Split data
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42
)

# -------------------------------
# Vectorize text
# -------------------------------
vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# -------------------------------
# Train model
# -------------------------------
model = LogisticRegression(max_iter=200)
model.fit(X_train_tfidf, y_train)

# -------------------------------
# Save model + vectorizer
# -------------------------------
import os
os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/fake_news_model.pkl")
joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")

print("✅ Fake News model and vectorizer saved in models/")