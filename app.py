import re
import pickle
import streamlit as st

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="IMDB Review Sentiment Classifier",
    page_icon="🎬",
    layout="centered"
)

# ----------------------------
# Load model & vectorizer (cached so they load only once)
# ----------------------------
@st.cache_resource
def load_artifacts():
    with open("imdb_logistic_regression_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

model, tfidf = load_artifacts()

# ----------------------------
# Same cleaning function used during training
# (must match the notebook exactly, or predictions will be wrong)
# ----------------------------
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>", " ", text)        # remove HTML tags e.g. <br />
    text = re.sub(r"[^a-z\s]", " ", text)      # keep only letters
    text = re.sub(r"\s+", " ", text).strip()   # collapse whitespace
    return text

# ----------------------------
# UI
# ----------------------------
st.title("🎬 IMDB Review Sentiment Classifier")
st.write(
    "Enter a movie review below and the model will predict whether the "
    "sentiment is **Positive** or **Negative**."
)
st.caption("Model: Logistic Regression + TF-IDF (unigrams & bigrams, max 10,000 features)")

review_text = st.text_area(
    "Movie review",
    height=200,
    placeholder="Type or paste a movie review here..."
)

if st.button("Predict Sentiment", type="primary"):
    if not review_text.strip():
        st.warning("Please enter a review before predicting.")
    else:
        cleaned = clean_text(review_text)
        vectorized = tfidf.transform([cleaned])

        prediction = model.predict(vectorized)[0]
        proba = model.predict_proba(vectorized)[0]

        label = "Positive 😊" if prediction == 1 else "Negative 😞"
        confidence = proba[prediction]

        st.subheader("Result")
        if prediction == 1:
            st.success(f"**Sentiment: {label}**")
        else:
            st.error(f"**Sentiment: {label}**")

        st.write(f"Confidence: **{confidence * 100:.2f}%**")

        with st.expander("See prediction probabilities"):
            st.write(f"Negative: {proba[0] * 100:.2f}%")
            st.write(f"Positive: {proba[1] * 100:.2f}%")

        with st.expander("See cleaned text used for prediction"):
            st.code(cleaned if cleaned else "(empty after cleaning)")

st.markdown("---")
st.caption("Built with Streamlit • TF-IDF + Logistic Regression trained on the IMDB Dataset of 50K Movie Reviews")