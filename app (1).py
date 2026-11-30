import os
import re
import time

import streamlit as st
import torch
from transformers import T5ForConditionalGeneration, T5Tokenizer

DEFAULT_MODEL = "google-t5/t5-small"
MAX_INPUT_TOKENS = 512

SAMPLES = {
    "🍕 Dinner plans": (
        "Emma: Hey, are you free this Saturday?\n"
        "Jack: Yeah, why?\n"
        "Emma: Sara and I are going to the new Italian place near the mall. Want to join?\n"
        "Jack: Sounds great! What time?\n"
        "Emma: Around 7 pm. I'll book a table for three.\n"
        "Jack: Perfect, see you there!"
    ),
    "💼 Work update": (
        "Ali: Did you finish the report for the client?\n"
        "Hina: Almost. I just need to add the charts.\n"
        "Ali: The meeting got moved to 10 am tomorrow, so we need it tonight.\n"
        "Hina: Okay, I'll send it to you by 9 pm.\n"
        "Ali: Thanks, I'll review it before bed."
    ),
    "💻 Tech trouble": (
        "Tom: My laptop won't turn on since morning.\n"
        "Lisa: Did you try holding the power button for 30 seconds?\n"
        "Tom: Yes, nothing happens.\n"
        "Lisa: Check the charger, it might be faulty. I have a spare one you can borrow.\n"
        "Tom: That would be great, can you bring it to the office?\n"
        "Lisa: Sure, I'll give it to you at lunch."
    ),
    "📦 Order issue": (
        "Sana: Hi, I ordered a blue jacket last week but received a black one.\n"
        "Support: I'm sorry about that. Could you share your order number?\n"
        "Sana: It's 48213.\n"
        "Support: Thanks. I'll arrange a replacement, and you'll get the blue jacket in 3 days.\n"
        "Sana: Do I need to return the black one?\n"
        "Support: Yes, a courier will pick it up tomorrow."
    ),
}

st.set_page_config(
    page_title="AI Text Summarizer",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = """
<style>
#MainMenu, footer {visibility: hidden;}
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1150px;}

.hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 55%, #db2777 100%);
    border-radius: 18px; padding: 2.2rem 2.4rem; color: #fff; margin-bottom: 1.6rem;
    box-shadow: 0 10px 30px rgba(79, 70, 229, 0.25);
}
.hero h1 {color: #fff; margin: 0 0 .35rem 0; font-size: 2.3rem; font-weight: 800; letter-spacing: -.5px;}
.hero p {margin: 0; font-size: 1.05rem; opacity: .92;}
.badges {margin-top: 1rem;}
.badge {
    display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);
    padding: .22rem .75rem; border-radius: 999px; font-size: .78rem; margin-right: .45rem; font-weight: 600;
}

.section-title {font-size: 1.05rem; font-weight: 700; margin: .2rem 0 .6rem 0;}

.summary-card {
    border-left: 5px solid #7c3aed; border-radius: 12px; padding: 1.2rem 1.4rem;
    background: rgba(124, 58, 237, 0.08); font-size: 1.12rem; line-height: 1.6;
}
.summary-label {
    font-size: .72rem; text-transform: uppercase; letter-spacing: 1.2px; color: #7c3aed;
    font-weight: 700; margin-bottom: .4rem;
}

div[data-testid="stMetric"] {
    background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.18);
    padding: .8rem 1rem; border-radius: 12px;
}
div[data-testid="stMetricValue"] {font-size: 1.5rem;}

.stButton > button {border-radius: 10px; font-weight: 600;}
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #4f46e5, #7c3aed); border: none; color: #fff;
    padding: .65rem 1rem;
}
.stButton > button[kind="primary"]:hover {filter: brightness(1.1); border: none; color: #fff;}

.footer {text-align: center; opacity: .6; font-size: .82rem; margin-top: 2.5rem;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------- logic ----------------
def get_secret(key: str):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass  # no secrets file (e.g. running locally)
    return os.environ.get(key)


def clean_data(text: str) -> str:
    """Same preprocessing as the training notebook."""
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*?>", " ", text)
    return text.strip().lower()


@st.cache_resource(show_spinner="Loading model, please wait...")
def load_model(model_name: str, token):
    tokenizer = T5Tokenizer.from_pretrained(model_name, token=token)
    model = T5ForConditionalGeneration.from_pretrained(model_name, token=token)
    model.eval()
    return tokenizer, model


def summarize(text, tokenizer, model, max_length, num_beams):
    cleaned = clean_data(text)
    full_len = len(tokenizer(cleaned)["input_ids"])
    inputs = tokenizer(
        cleaned, max_length=MAX_INPUT_TOKENS, truncation=True, return_tensors="pt"
    )
    with torch.no_grad():
        output_ids = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_length,
            num_beams=num_beams,
            early_stopping=True,
        )
    summary = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    return summary, full_len > MAX_INPUT_TOKENS


# ---------------- state ----------------
model_name = get_secret("MODEL_NAME") or DEFAULT_MODEL
hf_token = get_secret("HF_TOKEN")

st.session_state.setdefault("dialogue", "")
st.session_state.setdefault("history", [])


def set_sample(name: str):
    st.session_state["dialogue"] = SAMPLES[name]


def clear_text():
    st.session_state["dialogue"] = ""


# ---------------- sidebar ----------------
with st.sidebar:
    st.markdown("## ⚙️ Settings")
    max_length = st.slider("Max summary length", 30, 150, 150, step=10, help="Maximum tokens in the summary.")
    num_beams = st.slider("Beam search width", 1, 8, 4, help="Higher = better quality but slower.")

    st.markdown("---")
    st.markdown("## ℹ️ About")
    st.markdown(
        f"""
**Model:** `{model_name}`
**Architecture:** T5-Small
**Dataset:** SAMSum
**Max input:** {MAX_INPUT_TOKENS} tokens
"""
    )
    if model_name == DEFAULT_MODEL:
        st.warning("Base `t5-small` is loaded, not the fine-tuned model. Set `MODEL_NAME` in Secrets.")

    if st.session_state["history"]:
        st.markdown("---")
        if st.button("🗑️ Clear history", use_container_width=True):
            st.session_state["history"] = []
            st.rerun()

# ---------------- hero ----------------
st.markdown(
    """
<div class="hero">
  <h1>📝 AI Text Summarizer</h1>
  <p>Turn long conversations into clear, concise summaries in seconds.</p>
  <div class="badges">
    <span class="badge">T5-Small</span><span class="badge">Fine-tuned on SAMSum</span>
    <span class="badge">Abstractive</span><span class="badge">Hugging Face + PyTorch</span>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------- main ----------------
tab_sum, tab_hist, tab_help = st.tabs(["✨ Summarize", "🕘 History", "❓ How it works"])

with tab_sum:
    left, right = st.columns(2, gap="large")

    with left:
        st.markdown('<div class="section-title">Your conversation</div>', unsafe_allow_html=True)
        st.caption("Try a sample:")
        chip_cols = st.columns(len(SAMPLES))
        for col, name in zip(chip_cols, SAMPLES):
            col.button(name, key=f"s_{name}", on_click=set_sample, args=(name,), use_container_width=True)

        text = st.text_area(
            "Conversation",
            key="dialogue",
            height=280,
            label_visibility="collapsed",
            placeholder="Paste a conversation here...\n\nAmanda: I baked cookies. Do you want some?\nJerry: Sure!",
        )
        n_words = len(text.split())
        st.caption(f"{n_words} words · {len(text)} characters")

        b1, b2 = st.columns([3, 1])
        go = b1.button("✨ Generate summary", type="primary", use_container_width=True)
        b2.button("Clear", on_click=clear_text, use_container_width=True)

    with right:
        st.markdown('<div class="section-title">Summary</div>', unsafe_allow_html=True)
        out = st.container()

        if go:
            if not text.strip():
                out.error("Please enter some text first.")
            else:
                try:
                    tokenizer, model = load_model(model_name, hf_token)
                    start = time.time()
                    with out, st.spinner("Generating summary..."):
                        summary, truncated = summarize(text, tokenizer, model, max_length, num_beams)
                    elapsed = time.time() - start

                    st.session_state["history"].insert(
                        0, {"input": text, "summary": summary, "time": time.strftime("%H:%M:%S")}
                    )
                    st.session_state["last"] = {
                        "summary": summary, "truncated": truncated,
                        "in_words": n_words, "time": elapsed,
                    }
                except Exception as e:
                    out.error(f"Could not load the model or generate a summary: {e}")

        last = st.session_state.get("last")
        if last:
            out.markdown(
                f'<div class="summary-card"><div class="summary-label">Generated summary</div>'
                f'{last["summary"] or "(empty summary generated)"}</div>',
                unsafe_allow_html=True,
            )
            out_words = len(last["summary"].split())
            ratio = (1 - out_words / last["in_words"]) * 100 if last["in_words"] else 0
            m1, m2, m3 = out.columns(3)
            m1.metric("Summary words", out_words)
            m2.metric("Reduced by", f"{max(ratio, 0):.0f}%")
            m3.metric("Time", f"{last['time']:.1f}s")
            if last["truncated"]:
                out.info(f"Input exceeded {MAX_INPUT_TOKENS} tokens and was truncated; some details may be missing.")
            out.download_button(
                "⬇️ Download summary (.txt)", last["summary"], file_name="summary.txt", use_container_width=True
            )
            with out.expander("📋 Copy text"):
                st.code(last["summary"], language=None, wrap_lines=True)
        else:
            out.info("Your summary will appear here. Paste a conversation or pick a sample, then click **Generate summary**.")

with tab_hist:
    if not st.session_state["history"]:
        st.info("No summaries yet. Generated summaries from this session will be listed here.")
    for i, item in enumerate(st.session_state["history"]):
        with st.expander(f"{item['time']} — {item['summary'][:70]}", expanded=(i == 0)):
            st.markdown("**Input**")
            st.text(item["input"])
            st.markdown("**Summary**")
            st.success(item["summary"])

with tab_help:
    st.markdown(
        f"""
### How it works
1. Your text is cleaned (lowercased, extra spaces and tags removed), the same way as during training.
2. It is tokenized and fed to a **T5-Small** encoder–decoder model fine-tuned on the **SAMSum** dialogue dataset.
3. The model generates a new summary using **beam search**, so it writes new sentences rather than copying lines.

### Tips
- Works best on casual, chat-style conversations with speaker names.
- Inputs longer than **{MAX_INPUT_TOKENS} tokens** are truncated.
- Increase beam width for better quality; decrease it for speed.

### Limitations
Summaries are machine-generated and can miss or misstate details. Review important ones before relying on them.
"""
    )

st.markdown(
    '<div class="footer">AI-Powered Text Summarizer · FA24-BSE-092 · Built with Streamlit & Hugging Face</div>',
    unsafe_allow_html=True,
)
