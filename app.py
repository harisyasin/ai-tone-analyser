import streamlit as st
from transformers import pipeline

st.set_page_config(page_title="AI Tone Analyser", page_icon="🙂")

@st.cache_resource(show_spinner=False)
def load_pipeline():
    return pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        device=-1  # force CPU for reliability
    )

sentiment_pipeline = load_pipeline()

st.title("AI Tone Analyser")
st.write("Type text below and click **Analyse**")

text = st.text_area(
    "Enter text here",
    height=150,
    placeholder="e.g. I loved that movie!"
)

if st.button("Analyse"):
    if not text.strip():
        st.warning("Please type some text first.")
    else:
        with st.spinner("Analysing..."):
            result = sentiment_pipeline(text[:1000])[0]
        label = result["label"]
        score = result["score"]
        st.markdown(f"### Result: **{label}** (Confidence: {score:.2f})")