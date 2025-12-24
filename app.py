import streamlit as st
import pickle

# Load model and vectorizer
@st.cache_resource
def load_model():
    with open("disaster_tweet_model.pkl", "rb") as f:
        data = pickle.load(f)
    return data["model"], data["vectorizer"]

model, vectorizer = load_model()

# Page config
st.set_page_config(
    page_title="Disaster Tweet Classifier",
    page_icon="🚨",
    layout="centered"
)

# UI
st.title("🚨 Disaster Tweet Classification App")
st.write("Enter a tweet to predict whether it is disaster-related.")

tweet = st.text_area("✍️ Enter Tweet Text")

if st.button("Predict"):
    if tweet.strip() == "":
        st.warning("Please enter some tweet text.")
    else:
        tweet_vec = vectorizer.transform([tweet])
        prediction = model.predict(tweet_vec)[0]

        if prediction == 1:
            st.error("🚨 Disaster Tweet Detected")
        else:
            st.success("✅ Non-Disaster Tweet")

st.markdown("---")
st.caption("NLP-based Disaster Detection | Streamlit App")
