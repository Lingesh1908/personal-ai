# MyAI — Streamlit starter

MyAI is an open-weight AI demo with chat, document Q&A (RAG) for PDF/TXT/DOCX, and explicit session memory. It does not call a paid AI API.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The first run downloads the selected Hugging Face model and embedding model. The default language model is `Qwen/Qwen3-0.6B`, chosen as a smaller demo model. You can set `MYAI_MODEL_ID` to another compatible causal language model, but larger models need much more RAM/GPU memory.

## Deploy to Streamlit Community Cloud

1. Create a new GitHub repository (for example, `myai-streamlit`).
2. Upload `app.py`, `requirements.txt`, `README.md`, and `.gitignore` to the repository root.
3. Open Streamlit Community Cloud at https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select the repository and branch, and set the main file path to `app.py`.
5. Deploy. The first build can take several minutes while packages and model files download.

## Resource and privacy notes

- Free Streamlit hosting is CPU/RAM limited. Even the small model may be slow or exceed the available memory; Qwen3-1.7B/4B is not a safe assumption for free hosting. If this happens, keep Streamlit as the UI and move inference to a separate machine/server with sufficient resources.
- Uploaded documents, embeddings, chat, and memories in this starter are kept in Streamlit session memory, not durable storage. They can disappear when a session or app restarts. Do not use this as permanent storage for important documents.
- Do not commit private documents, model weights, access tokens, or secrets to GitHub.
- Review the model card and license for any model you choose.

## Files

- `app.py` — Streamlit UI, model inference, document parsing, embedding retrieval, session memory.
- `requirements.txt` — Python dependencies.
