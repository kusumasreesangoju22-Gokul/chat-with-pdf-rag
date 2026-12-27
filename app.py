import os
import tempfile
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import (
    GoogleGenerativeAIEmbeddings,
    ChatGoogleGenerativeAI,
)

st.title("Chat with PDF (RAG)")

api_key = st.sidebar.text_input("Gemini API Key", type="password")
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file and api_key:
  os.environ["GOOGLE_API_KEY"] = api_key

  with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
    tmp.write(uploaded_file.read())
    pdf_path = tmp.name

  docs = PyPDFLoader(pdf_path).load()
  chunks = RecursiveCharacterTextSplitter(
      chunk_size=1000, chunk_overlap=150
  ).split_documents(docs)

  embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")
  vector_store = FAISS.from_documents(chunks, embeddings)

  question = st.text_input("Ask a question about your PDF:")
  if question:
    with st.spinner("Thinking..."):
      matches = vector_store.similarity_search(question, k=3)
      context = "\n\n".join(doc.page_content for doc in matches)
      llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
      reply = llm.invoke(
          f"Answer using only this context.\n{context}\n\nQuestion:"
          f" {question}"
      )
      if isinstance(reply.content, list):
        answer = "".join(
            part.get("text", "")
            for part in reply.content
            if isinstance(part, dict)
        )
      else:
        answer = reply.content
      st.markdown(answer)
