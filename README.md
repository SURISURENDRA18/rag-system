RAG-Based Question Answering System

Overview:

This project implements a Retrieval-Augmented Generation (RAG) system that allows users to:
		Upload documents (PDF / TXT)
		Automatically process and index them
		Ask questions based on document content
		Get accurate answers using an LLM (Groq - LLaMA 3.3)

The system uses FAISS for vector search + CrossEncoder reranking to improve retrieval accuracy.

Features
		PDF & TXT document support
		Text cleaning and chunking (800 size, 100 overlap)
		Embeddings using all-mpnet-base-v2
		FAISS vector database (in-memory)
		CrossEncoder reranking for better relevance
		Groq LLM for answer generation
		Streaming responses (real-time)
		Streamlit chat UI

Setup Instructions (Mac M2)
1️)Create Virtual Environment (Python 3.11)
python3.11 -m venv venv
source venv/bin/activate

2️)Install Dependencies
pip install --upgrade pip
pip install -r requirements.txt

3️) Set Environment Variables (IMPORTANT)
export GROQ_API_KEY="your_api_key_here"
export GROQ_MODEL="llama-3.3-70b-versatile"

4)Run Backend (FastAPI):
uvicorn app.main:app --reload

5)Run Frontend (Streamlit):
streamlit run streamlit_app/app.py


   LLM Usage & API Key Notice
  Important Note on API Usage

This project uses Groq LLM (LLaMA 3.3) for answer generation.

API Key Requirements
		You must provide your own valid GROQ API Key
		Set it using environment variables:
    export GROQ_API_KEY="your_api_key"
export GROQ_MODEL="llama-3.3-70b-versatile"

API Key Expiry / Deletion
		Some API keys may:
		Expire automatically
		Be revoked or deleted (e.g., within ~7 days depending on account usage/policy)

If your key stops working, you may see errors like:
401 - Invalid API Key

Solution:
		Generate a new key from: https://console.groq.com/keys
		Replace your old key

Quota / Rate Limits
If API quota is exceeded, responses may fail or stop
		You may see:
		Empty responses
		Errors in UI
		Streaming interruptions

Solution:
		Wait for quota reset
		Or use a new API key

    Testing Tip

Before using the UI, verify your API key:
echo $GROQ_API_KEY

Important
		This system does not include a default API key
		Each user must configure their own key to use the LLM




Usage:
	1.	Upload a PDF or TXT file
	2.	Wait for processing
	3.	Ask questions like:
		“What is this document about?”
		“Summarize this document”
	4.	Get answers in real-time


How It Works:
	1.	Upload document → text extraction (PyMuPDF)
	2.	Clean text → remove noise
	3.	Chunk text (800 size, overlap 100)
	4.	Generate embeddings (MPNet)
	5.	Store in FAISS
	6.	Query → retrieve top chunks
	7.	Rerank using CrossEncoder
	8.	Send context to Groq LLM
	9.	Stream response to UI


Tech Stack:
    1)	Backend: FastAPI
	2)	Frontend: Streamlit
	3)	Embeddings: HuggingFace (MPNet)
	4)	Vector DB: FAISS
	5)	Reranker: CrossEncoder (MS MARCO)
	6)	LLM: Groq (LLaMA 3.3)

Notes:
		FAISS is in-memory → data resets on restart
		Always upload document after restarting server
		Large PDFs may take a few seconds to process



    Author
Harijana Surendra