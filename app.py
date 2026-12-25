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
        pages = [p.extract_text() or "" for p in PdfReader(pdf).pages]
    except Exception:
        st.error("Couldn't read this PDF. Please try another one.")
        st.stop()

    chunks = []  # (page number, text)
    for number, page in enumerate(pages, start=1):
        for i in range(0, len(page), 800):
            piece = page[i:i+1000]
            if piece.strip():
                chunks.append((number, piece))

    if not chunks:
        st.error("No text found. Scanned PDFs won't work.")
        st.stop()

    texts = [c for _, c in chunks]
    vectors = TfidfVectorizer(stop_words="english").fit_transform(texts + [question])
    scores = cosine_similarity(vectors[-1], vectors[:-1])[0]

    # top 4 matches, plus the chunk that follows each one
    picked = set()
    for i in scores.argsort()[::-1][:4]:
        picked.update([int(i), min(int(i) + 1, len(chunks) - 1)])

    context = "\n---\n".join(
        f"[Page {chunks[i][0]}]\n{chunks[i][1]}" for i in sorted(picked)
    )

    client = genai.Client(api_key=st.secrets["GEMINI_API_KEY"])
    prompt = f"Answer only from these notes. If the answer isn't there, say so. Mention the page numbers you used.\n\nNotes:\n{context}\n\nQuestion: {question}"

    with st.spinner("Thinking..."):
        for model in ["gemini-3.8-flash", "gemini-3.5-flash-lite"]:
            try:
                reply = client.models.generate_content(model=model, contents=prompt)
                st.write(reply.text)
                with st.expander("Notes sent to the AI"):
                    for i in sorted(picked):
                        st.markdown(f"**Page {chunks[i][0]}**")
                        st.text(chunks[i][1])
                break
            except Exception as e:
                print(model, "failed:", e)
        else:
            st.warning("The AI is busy or the free limit is used up. Please try again later.")
