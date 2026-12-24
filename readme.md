# AI Document Assistant

**Live app:** https://ai-document-assisttantt.streamlit.app/

## Introduction

AI Document Assistant helps you find answers in your documents without reading them from start to finish. Upload PDF, DOCX, TXT or MD files, or load them from a Google Drive link, then ask a question in plain language.

The app uses Retrieval-Augmented Generation (RAG): it finds the most relevant parts of your documents with semantic and keyword search, then a Groq-hosted model answers from those parts. The retrieved text is shown below each answer, with the filename and page number where available, so you can check it.

## Setup (Python 3.12)

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Get a key at https://console.groq.com/keys and create `.streamlit/secrets.toml`:

```toml
GROQ_API_KEY = "your_key_here"
```

Add `.streamlit/secrets.toml` to `.gitignore`. Then run:

```bash
streamlit run app.py
```

The first run downloads the embedding model, so it needs internet and takes longer.

**Streamlit Community Cloud:** choose Python 3.12 in Advanced settings and paste the key line into Secrets.

## How it works

1. **Extract:** one function per file type keeps the filename and, for PDFs, the page number.
2. **Chunk:** text is split into 800-character pieces with 150 characters of overlap. Chunks do not cross PDF pages.
3. **Embed:** `all-MiniLM-L6-v2` turns each chunk into a vector. Results are cached, so files are embedded once.
4. **Search:** FAISS finds similar meaning (70%) and keyword matching finds exact words (30%).
5. **Answer:** the top 5 chunks and your question go to Groq, which is told to use only that text.

## Google Drive

Share the file or folder as **Anyone with the link**, paste the link, and click **Load from Drive**.
Loading a new link replaces the earlier Drive files; uploaded files stay.
Private files are not supported. Upload native Google Docs as DOCX for reliable results.

## Limitations

- Scanned PDFs need OCR, which is not included.
- The embedding model works best with English.
- "Summarize the whole document" only sees the top 5 chunks.
- Retrieved text is sent to Groq, so avoid confidential files unless that is acceptable.

## Author

Connect with me on [LinkedIn](https://www.linkedin.com/in/riaz-ud-din-0918a3271/).
