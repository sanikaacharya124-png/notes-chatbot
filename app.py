import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

st.title("Ask My Notes")
pdf = st.file_uploader("Upload a PDF", type="pdf")
question = st.text_input("Ask a question")

if pdf and question:
    text = " ".join(p.extract_text() or "" for p in PdfReader(pdf).pages)
    if not text.strip():
        st.error("No text found. Scanned PDFs won't work.")
        st.stop()

    # split into overlapping chunks
    chunks = [text[i:i+1000] for i in range(0, len(text), 800)]

    # find the 3 chunks closest to the question
    vectors = TfidfVectorizer().fit_transform(chunks + [question])
    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]
    context = "\n---\n".join(chunks[i] for i in scores.argsort()[::-1][:3])

    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    reply = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=f"Answer only from these notes. If the answer isn't there, say so.\n\nNotes:\n{context}\n\nQuestion: {question}",
    )
    st.write(reply.text)
