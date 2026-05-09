import streamlit as st
from dotenv import load_dotenv
import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_community.vectorstores import Chroma

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.chains import RetrievalQA

# Load API key
load_dotenv()

# Streamlit UI
st.set_page_config(page_title="AI PDF Chatbot")

st.title("📄 AI PDF Chatbot using RAG")

# Upload PDF
uploaded_file = st.file_uploader(
    "Upload your PDF",
    type="pdf"
)

if uploaded_file:

    # Save uploaded PDF temporarily
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as tmp_file:

        tmp_file.write(uploaded_file.read())

        pdf_path = tmp_file.name

    st.success("PDF Uploaded Successfully ✅")

    # Load PDF
    loader = PyPDFLoader(pdf_path)

    documents = loader.load()

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    # Embedding model
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create vector DB
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory="chroma_db"
    )

    # Retriever
    retriever = vector_store.as_retriever()

    # Gemini LLM
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        temperature=0.3
    )

    # QA Chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )

    # User Question
    user_question = st.text_input(
        "Ask Question from PDF"
    )

    if user_question:

        with st.spinner("Thinking..."):

            response = qa_chain.invoke(
                {"query": user_question}
            )

            answer = response["result"]

            st.write("## Answer")
            st.write(answer)

            # Show Sources
            st.write("## Source Chunks")

            for doc in response["source_documents"]:
                st.write(doc.page_content)
                st.write("---")