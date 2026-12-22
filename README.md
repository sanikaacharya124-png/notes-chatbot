# Ask My Notes

A chatbot that answers questions from your PDF notes. It uses RAG (Retrieval-Augmented Generation).

**Live app:** https://notes-chatbot-bjprnkcs82gvbr3ctxzqcb.streamlit.app/

![Demo](demo.png)

## How it works
1. Upload a PDF
2. The app reads the text and splits it into small chunks
3. It finds the chunks most related to your question using TF-IDF
4. Gemini writes an answer using those chunks

## Tools used
- Python
- Streamlit
- pypdf
- scikit-learn
- Gemini API

## Limitations
- Scanned or handwritten PDFs do not work
- Broad questions may get incomplete answers

## Future improvements
- Show which part of the notes each answer came from
- Support multiple PDFs
