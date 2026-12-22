import streamlit as st
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from google import genai

st.title("Ask My Notes")
st.caption("Upload a text-based PDF. Don't upload private documents.")
pdf = st.file_uploader("Upload a PDF", type="pdf")
question = st.text_input("Ask a question and press Enter")

if pdf and question:
    try:
        text = " ".join(p.extract_text() or "" for p in PdfReader(pdf).pages)
    except Exception:
        st.error("Couldn't read this PDF. Please try another one.")
        st.stop()

    if not text.strip():
        st.error("No text found. Scanned PDFs won't work.")
        st.stop()

    chunks = [text[i:i+1000] for i in range(0, len(text), 800)]
    vectors = TfidfVectorizer().fit_transform(chunks + [question])
    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]
    context = "\n---\n".join(chunks[i] for i in scores.argsort()[::-1][:6])

    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    prompt = f"Answer only from these notes. If the answer isn't there, say so.\n\nNotes:\n{context}\n\nQuestion: {question}"

    with st.spinner("Thinking..."):
        for model in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
            try:
                reply = client.models.generate_content(model=model, contents=prompt)
                st.write(reply.text)
                break
            except Exception as e:
                print(model, "failed:", e)
        else:
            st.warning("The AI is busy or the free limit is used up. Please try again later.")
