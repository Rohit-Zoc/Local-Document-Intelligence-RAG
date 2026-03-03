"""
Dotnet PDF Chatbot - Streamlit Interface
A chatbot that answers questions based on the provided Dotnet PDF.
"""

import os
import traceback
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_ollama.llms import OllamaLLM
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate

# Paths (relative to script location)
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PDF_PATH = os.path.join(_BASE_DIR, "data", "Dotnet.pdf")
CHROMA_DIR = os.path.join(_BASE_DIR, "chroma_db")
EMBEDDING_MODEL = "mxbai-embed-large"
# Use a lighter model to avoid memory issues (deepseek-r1 needs ~5.5GB)
LLM_MODEL = "llama3.2"  # ~2GB - use phi3, mistral, or llama3.2 if you have them


@st.cache_resource
def load_vectorstore():
    """Load or create the Chroma vector store from the PDF."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
        )
        return vectorstore

    if not os.path.exists(PDF_PATH):
        st.error(f"PDF not found at {PDF_PATH}. Please ensure data/Dotnet.pdf exists.")
        st.stop()

    with st.spinner("Loading PDF and creating embeddings..."):
        loader = PyPDFLoader(PDF_PATH)
        documents = loader.load()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=300,
            chunk_overlap=50,
        )
        chunks = text_splitter.split_documents(documents)
        vectorstore = Chroma.from_documents(
            documents=chunks,
            persist_directory=CHROMA_DIR,
            embedding=embeddings,
        )
    return vectorstore


@st.cache_resource
def create_qa_chain(_vectorstore):
    """Create the Retrieval QA chain. _vectorstore uses underscore so Streamlit doesn't hash it (non-hashable)."""
    llm = OllamaLLM(model=LLM_MODEL, num_predict=2048)
    retriever = _vectorstore.as_retriever()

    system_prompt = (
        "You are a helpful AI assistant specialized in answering questions based on a PDF about .NET/Dotnet. "
        "Use ONLY the provided context to answer. If the answer is not in the context, say: "
        "'I don't know the answer to your question based on the provided PDF.'"
    )
    user_prompt = "Context:\n{context}\n\nQuestion:\n{question}\n"
    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template=system_prompt + "\n\n" + user_prompt,
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=False,
    )
    return qa


def main():
    st.set_page_config(
        page_title="Dotnet PDF Chatbot",
        page_icon="📄",
        layout="centered",
    )
    st.title("Dotnet PDF Chatbot")
    st.markdown("Ask questions about the provided .NET/Dotnet PDF document.")

    try:
        vectorstore = load_vectorstore()
        qa_chain = create_qa_chain(vectorstore)
    except Exception as e:
        st.error(f"Failed to load chatbot: {e}")
        with st.expander("Error details (click to expand)"):
            st.code(traceback.format_exc())
        st.info(
            "**Common fixes:**\n"
            "- Start Ollama: `ollama serve`\n"
            "- Pull models: `ollama pull mxbai-embed-large` and `ollama pull llama3.2`\n"
            "- Ensure `data/Dotnet.pdf` exists"
        )
        return

    # Question input section
    st.subheader("Ask a Question")
    question = st.text_area(
        "Enter your question:",
        placeholder="e.g., How do you create a Controller in ASP.NET MVC?",
        height=100,
        key="question_input",
    )

    st.caption(
        "⚠️ **Disclaimer:** I only know about the provided PDF related to Dotnet. Please ask only questions from the provided PDF."
    )

    if st.button("Get Answer", type="primary"):
        if not question or not question.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Thinking..."):
                try:
                    result = qa_chain.invoke({"query": question.strip()})
                    answer = result.get("result", "No answer generated.")
                except Exception as e:
                    answer = f"Error: {e}"
                    st.error(str(e))

            # Answer section
            st.subheader("Answer")
            st.markdown("---")
            st.markdown(answer)
            st.markdown("---")


if __name__ == "__main__":
    main()
