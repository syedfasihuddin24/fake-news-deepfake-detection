import joblib
import streamlit as st

# Load pre-trained model and vectorizer
model = joblib.load("model.joblib")
vectorizer = joblib.load("vectorizer.joblib")

# Streamlit UI
st.title("📰 Fake News Detector")

user_input = st.text_area("Enter a news article text:")

if st.button("Predict"):
    if user_input.strip() != "":
        input_tfidf = vectorizer.transform([user_input])
        prediction = model.predict(input_tfidf)[0]

        if prediction == 1:
            st.success("✅ This looks like REAL news.")
        else:
            st.error("⚠️ This looks like FAKE news.")
    else:
        st.warning("Please enter some text to analyze.")