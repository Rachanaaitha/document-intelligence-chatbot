# Document Intelligence Chatbot

A smart chatbot that answers questions using both uploaded documents and web search with intelligent routing.

## Overview

This Document Intelligence Chatbot processes PDF documents and provides intelligent responses by automatically deciding when to use document content versus web search. It features semantic search capabilities and clear source attribution.

## Features

- PDF document processing and text extraction
- Intelligent query routing between documents and web search
- FAISS vector database for semantic similarity search
- Streamlit web interface for easy interaction
- Source attribution for both document and web sources
- Automatic web search for technical and current topics

## Installation

1. Clone the repository:
```bash
git clone https://github.com/Rachanaaitha/document-intelligence-chatbot.git
cd document-intelligence-chatbot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
streamlit run app.py
```

4. Open http://localhost:8501 in your browser

## Usage

1. Upload PDF documents using the sidebar
2. Process the documents by clicking "Process Documents"
3. Ask questions in the chat interface
4. View sources for each response in the expandable sections

## Query Routing

The chatbot automatically routes queries:

**Document Mode:**
- Questions about uploaded document content
- Specific topics present in your PDFs
- Story-based or contextual queries

**Web Search Mode:**
- Technical explanations ("what is machine learning")
- Current topics ("latest trends 2024")
- General knowledge questions
- Comparative queries ("Python vs Java")

## Project Structure

- app.py - Main Streamlit application
- strict_chat_engine.py - Query routing and response generation
- document_processor.py - PDF processing and text splitting
- vector_store.py - FAISS vector database management
- web_search.py - Web search integration
- requirements.txt - Python dependencies

## Technical Details

- Vector Database: FAISS
- Embeddings: Sentence Transformers
- Document Processing: PyPDF2 + LangChain
- Web Search: DuckDuckGo API
- Frontend: Streamlit

## License

This project is licensed under the MIT License.
