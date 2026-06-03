import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_groq import ChatGroq
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
print("Groq OK")

from langchain.chains import RetrievalQA
print("RetrievalQA OK")

# 1. Load Environment Variables (API Keys)
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")

# 2. Page Configuration
st.set_page_config(page_title="AI Research Assistant", layout="wide")
st.title("📄 AI Research Paper Assistant")
st.markdown("---")

# 3. Sidebar - Instructions
with st.sidebar:
    st.header("How to use:")
    st.write("1. Upload a Research PDF")
    st.write("2. Wait for processing")
    st.write("3. Ask questions or get a summary")
    
    if not groq_api_key:
        st.error("Missing GROQ_API_KEY! Please check your .env file.")

# 4. File Upload Logic
uploaded_file = st.file_uploader("Upload your Research Paper (PDF)", type="pdf")

if uploaded_file and groq_api_key:
    # Save the uploaded file temporarily to disk
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getvalue())

    st.info("🔄 Processing PDF... This may take a moment.")

    # A. Load and Split PDF
    try:
        loader = PyPDFLoader("temp.pdf")
        documents = loader.load()
        
        # Split text into small chunks so the AI can read it
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_documents(documents)
        
        # B. Create FREE Local Embeddings
        # (This turns text into math. It downloads a small model the first time)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        
        # C. Store in Vector Database (ChromaDB)
        vectorstore = Chroma.from_documents(chunks, embeddings)
        
        # D. Setup the AI Model (using Groq Llama-3)
        llm = ChatGroq(
            groq_api_key=groq_api_key, 
            model_name="llama-3.1-8b-instant", 
            temperature=0
        )
        
        # E. Create Retrieval Chain
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm, 
            chain_type="stuff", 
            retriever=vectorstore.as_retriever()
        )

        st.success("✅ Paper Processed Successfully!")

        # 5. UI TABS for Features
        tab1, tab2, tab3 = st.tabs(["💬 Chat with Paper", "📝 Auto-Summary", "🔍 Lit Review Helper"])

        with tab1:
            st.subheader("Ask anything about the paper")
            user_question = st.text_input("Example: What is the main methodology used?")
            if user_question:
                with st.spinner("Thinking..."):
                    response = qa_chain.invoke(user_question)
                    st.write("**AI Response:**")
                    st.write(response["result"])

        with tab2:
            st.subheader("Executive Summary")
            if st.button("Generate Summary"):
                with st.spinner("Summarizing..."):
                    summary_prompt = "Provide a professional summary of this paper. Include the objective, key findings, and conclusion."
                    summary = qa_chain.invoke(summary_prompt)
                    st.write(summary["result"])

        with tab3:
            st.subheader("Literature Review Tool")
            if st.button("Extract Key Citations & Findings"):
                with st.spinner("Extracting..."):
                    lit_prompt = "Identify the most important findings and any external researchers/papers cited in this document."
                    lit_review = qa_chain.invoke(lit_prompt)
                    st.write(lit_review["result"])

    except Exception as e:
        st.error(f"An error occurred: {e}")

else:
    st.info("Please upload a PDF file to begin.")