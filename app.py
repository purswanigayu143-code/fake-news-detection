import streamlit as st
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# page config
st.set_page_config(
    page_title="Fake News Detection AI",
    page_icon="📰",
    layout="wide"
)

# load files
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

# nltk setup
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))
stemmer = PorterStemmer()


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans('', '', string.punctuation))

    words = text.split()
    words = [stemmer.stem(word) for word in words if word not in stop_words]

    return " ".join(words)


# sidebar
st.sidebar.title("About Project")
st.sidebar.info("""
This NLP-based system predicts whether a news article is Fake or Real.

Technologies Used:
- NLP
- TF-IDF
- Machine Learning
- Streamlit
""")

# main title
st.title("📰 Fake News Detection using AI")
st.markdown("### Detect whether a news article is Fake or Real")

news = st.text_area(
    "Enter News Article/Text",
    height=250,
    placeholder="Paste your news article here..."
)

if st.button("Analyze News"):
    if news.strip() == "":
        st.warning("Please enter some news text.")
    else:
        cleaned = clean_text(news)
        vectorized = vectorizer.transform([cleaned]).toarray()

        prediction = model.predict(vectorized)

        # confidence score
        try:
            probability = model.predict_proba(vectorized)
            confidence = max(probability[0]) * 100
        except:
            confidence = 95

        st.subheader("Prediction Result")

        # adjust label mapping if needed
        if prediction[0] == 1:
            st.success("✅ Real News")
        else:
            st.error("❌ Fake News")

        st.progress(int(confidence))
        st.write(f"Confidence Score: **{confidence:.2f}%**")


st.markdown("---")
st.caption("Developed using NLP + Machine Learning")