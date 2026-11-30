import os
import re

import streamlit as st
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

DEFAULT_MODEL = "google-t5/t5-small"
MAX_INPUT_TOKENS = 512

SAMPLE_DIALOGUE = """Amanda: I baked cookies. Do you want some?
Jerry: Sure!
Amanda: I'll bring you tomorrow :-)"""

st.set_page_config(page_title="AI Text Summarizer", page_icon="📝", layout="centered")


def get_model_name() -> str:
    """MODEL_NAME from Streamlit secrets, then environment, then public T5-small."""
    try:
        if "MODEL_NAME" in st.secrets:
            return st.secrets["MODEL_NAME"]
    except Exception:
        pass  # no secrets file locally
    return os.environ.get("MODEL_NAME", DEFAULT_MODEL)


def clean_data(text: str) -> str:
    """Same preprocessing as the training notebook."""
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    return text.strip().lower()


@st.cache_resource(show_spinner="Loading model...")
def load_model(model_name: str):
    token = None
    try:
        token = st.secrets.get("HF_TOKEN")  # only needed for private repos
    except Exception:
        token = os.environ.get("HF_TOKEN")
    tokenizer = T5Tokenizer.from_pretrained(model_name, token=token)
    model = T5ForConditionalGeneration.from_pretrained(model_name, token=token)
    model.eval()
    return tokenizer, model


def summarize(text, tokenizer, model, max_length, num_beams):
    cleaned = clean_data(text)
    inputs = tokenizer(
        cleaned,
        max_length=MAX_INPUT_TOKENS,
        truncation=True,
        return_tensors="pt",
    )
    truncated = len(tokenizer(cleaned)["input_ids"]) > MAX_INPUT_TOKENS
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
        )
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return summary, truncated


# ---------------- UI ----------------
st.title("📝 AI Text Summarizer")
st.caption("Abstractive summarization of conversations with a fine-tuned T5-Small model (SAMSum).")

model_name = get_model_name()

with st.sidebar:
    st.header("Settings")
    max_length = st.slider("Max summary length (tokens)", 30, 150, 150, step=10)
    num_beams = st.slider("Beam search width", 1, 8, 4)
    st.divider()
    st.markdown(f"**Model:** `{model_name}`")
    if model_name == DEFAULT_MODEL:
        st.warning(
            "Using the base `t5-small` checkpoint, not the fine-tuned model. "
            "Set `MODEL_NAME` in Streamlit Secrets."
        )

if "dialogue" not in st.session_state:
    st.session_state["dialogue"] = ""

if st.button("Load sample dialogue"):
    st.session_state["dialogue"] = SAMPLE_DIALOGUE

text = st.text_area(
    "Enter a conversation or text",
    key="dialogue",
    height=250,
    placeholder="Paste a dialogue here, e.g.\nAmanda: I baked cookies. Do you want some?\nJerry: Sure!",
)
st.caption(f"{len(text.split())} words")

if st.button("Summarize", type="primary"):
    if not text.strip():
        st.error("Please enter some text first.")
    else:
        try:
            tokenizer, model = load_model(model_name)
            with st.spinner("Generating summary..."):
                summary, truncated = summarize(text, tokenizer, model, max_length, num_beams)
            st.subheader("Summary")
            st.success(summary if summary else "(empty summary generated)")
            if truncated:
                st.info(f"Input exceeded {MAX_INPUT_TOKENS} tokens and was truncated; some details may be missing.")
        except Exception as e:
            st.error(f"Could not load the model or generate a summary: {e}")

st.divider()
st.caption("Summaries are machine-generated; review important ones for accuracy.")
