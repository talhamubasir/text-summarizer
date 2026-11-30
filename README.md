# AI-Powered Text Summarizer

An abstractive text summarization application built with **T5-Small**, Hugging Face Transformers, PyTorch and Streamlit. It accepts a conversation/dialogue and generates a concise summary.

## Project details

- **Model:** T5-Small (`google-t5/t5-small`), fine-tuned in the project notebook
- **Dataset:** SAMSum
- **Training sample used in notebook:** 4,000
- **Validation sample used in notebook:** 500
- **Input length:** Up to 512 tokens (longer inputs are truncated)
- **Generated summary length:** Up to 150 tokens
- **Interface/deployment:** Streamlit

## Repository structure

```text
text-summarizer/
├── app.py
├── requirements.txt
└── README.md
```

The trained model is hosted separately on Hugging Face Hub. Do not upload a large model directory to GitHub unless you intentionally want to use Git LFS.

## 1. Train and upload your fine-tuned model to Hugging Face

Run your `text_summarizer.ipynb` notebook and make sure training completes and the model is saved in `saved_summary_model`.

Install the Hugging Face Hub library if needed:

```bash
pip install huggingface_hub
```

Log in to Hugging Face (run this in a notebook cell):

```python
from huggingface_hub import notebook_login
notebook_login()
```

Then upload the trained model and tokenizer:

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer

model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

repo_id = "YOUR_USERNAME/text-summarizer-t5-small"

model.push_to_hub(repo_id)
tokenizer.push_to_hub(repo_id)
```

Replace `YOUR_USERNAME` with your Hugging Face username. Confirm that the model repository is accessible to your Streamlit app. If it is private, you must also configure a Hugging Face access token in Streamlit Secrets and authenticate in `app.py`.

## 2. Upload the application to GitHub

Create a GitHub repository, for example `text-summarizer`, and upload:

- `app.py`
- `requirements.txt`
- `README.md`

You can also upload your notebook if you want to include the training work in the project repository. Do not upload dataset CSV files or model weights unless you have checked their size and licensing.

## 3. Connect GitHub to Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Sign in with your GitHub account.
3. Select **Create app**.
4. Choose your GitHub repository and branch.
5. Set the main file path to `app.py`.
6. Open **Advanced settings** before deploying.
7. Add the following variable under **Secrets**:

```toml
MODEL_NAME = "YOUR_USERNAME/text-summarizer-t5-small"
```

8. Deploy the app.

The app reads `MODEL_NAME` from its environment. If it is not configured, it loads the original public `google-t5/t5-small` checkpoint, which is **not your fine-tuned project model**. Set the secret to your uploaded fine-tuned repository before presenting the project.

## 4. Run locally (optional)

Use Python 3.10 or 3.11 for a straightforward setup.

```bash
python -m venv venv
```

Activate the environment:

**Windows**
```bash
venv\Scripts\activate
```

**macOS/Linux**
```bash
source venv/bin/activate
```

Install packages and start Streamlit:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Notes and limitations

- The notebook's preprocessing lowercases the dialogue and removes simple HTML-like tags; the app uses the same cleaning approach.
- The model input is limited to 512 tokens. Longer conversations are truncated, so some details may be omitted.
- The model generates summaries; always review important summaries for accuracy.
- The first deployment may take time because Streamlit needs to download the model from Hugging Face.
- The notebook currently uses a local saved model. Upload it to Hugging Face Hub as described above before expecting Streamlit to use your fine-tuned weights.
