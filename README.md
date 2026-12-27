# Chat with PDF (RAG)

A Retrieval-Augmented Generation (RAG) web app built with Python, Streamlit, LangChain, FAISS, and the Google Gemini API. Upload any PDF and ask questions grounded directly in the document.

## Live Demo
https://chat-with-pdf-rag-fdxddxhqhju2uqwbvqgqwn.streamlit.app

## How It Works
- Extracts text from uploaded PDFs using `PyPDFLoader` and splits it into overlapping chunks.
- Embeds chunks with `gemini-embedding-001` and indexes them in `FAISS`.
- Retrieves the top matching chunks and generates grounded answers using `gemini-3.5-flash-lite`.

## Run Locally
1. Install dependencies: `pip install -r requirements.txt`
2. Start the app: `streamlit run app.py`
3. Enter your Google Gemini API key in the sidebar and upload a PDF.

