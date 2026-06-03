# 📄 AI Research Paper Assistant

An interactive Streamlit-based web application that allows you to upload research papers (PDFs), ask questions about them, auto-generate executive summaries, and extract literature review details.

The application leverages local open-source embeddings for vector representation and the **Groq Cloud API** for lightning-fast LLM responses.

---

## 🚀 Features

*   **💬 Chat with Paper:** Ask any specific questions about the paper's methodology, results, or conclusions.
*   **📝 Auto-Summary:** Instantly generate a professional summary outlining the objectives, key findings, and conclusions.
*   **🔍 Literature Review Helper:** Extract key citations, external references, and core contributions from the paper automatically.

---

## 🛠️ Technology Stack

*   **Frontend UI:** [Streamlit](https://streamlit.io/)
*   **LLM Orchestration:** [LangChain](https://www.langchain.com/)
*   **AI Model Inference:** [Groq Cloud API](https://groq.com/) (`llama-3.1-8b-instant`)
*   **Vector Database:** [ChromaDB](https://www.trychroma.com/) (Local)
*   **Embeddings:** HuggingFace `all-MiniLM-L6-v2` (Local, run via `sentence-transformers`)
*   **PDF Parsing:** `pypdf`

---

## 📦 Installation & Setup

### 1. Clone or Download the Repository
Navigate to your project directory:
```bash
cd research-paper-ai
```

### 2. Set Up a Virtual Environment (Optional but Recommended)
If you haven't created a virtual environment yet:
```bash
# Create environment
python -m venv venv

# Activate on Windows:
.\venv\Scripts\activate

# Activate on macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
Install all required libraries listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a `.env` file in the root directory of the project and add your Groq API key:
```env
GROQ_API_KEY=your_groq_api_key_here
```
> ⚠️ **Note:** Do not share or commit this `.env` file to version control. It is already added to `.gitignore`.

---

## 🏃 Running the Application

Start the Streamlit server by running:
```bash
streamlit run app.py
```

This will spin up a local development server and automatically open the application in your default web browser (usually at `http://localhost:8501`).

---

## 📂 Project Structure

```text
research-paper-ai/
├── venv/                 # Python Virtual Environment
├── app.py                # Main Streamlit Application logic
├── requirements.txt      # Python Dependencies list
├── .env                  # API keys and secret keys (Git ignored)
├── .gitignore            # Tells Git which files to ignore
└── README.md             # Project documentation (This file)
```

---

## 💡 How It Works Under the Hood

1.  **PDF Loading:** The uploaded document is parsed page-by-page using LangChain's `PyPDFLoader`.
2.  **Text Splitting:** The document is split into smaller, overlapping chunks (1000 characters with 200 overlap) using `RecursiveCharacterTextSplitter`.
3.  **Embedding Generation:** Each text chunk is converted into vector representation (embeddings) locally using the HuggingFace `all-MiniLM-L6-v2` model.
4.  **Vector Store indexing:** The vectors are stored in a local, memory-backed `Chroma` database for semantic retrieval.
5.  **Retrieval QA:** When you ask a question, the vector store retrieves the most relevant chunks of text from the paper and feeds them as context to Groq's `llama-3.1-8b-instant` model to synthesize a response.
