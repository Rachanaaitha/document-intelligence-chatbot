import streamlit as st
import os
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from document_processor import DocumentProcessor
from vector_store import VectorStoreManager
from web_search import WebSearch
from strict_chat_engine import StrictChatEngine

st.set_page_config(
    page_title="Document Intelligence Chatbot",
    page_icon="🤖",
    layout="wide"
)

def initialize_session_state():
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = VectorStoreManager()
        st.session_state.vector_store.initialize_vector_store()
    
    if "web_search" not in st.session_state:
        st.session_state.web_search = WebSearch()
    
    if "chat_engine" not in st.session_state:
        st.session_state.chat_engine = StrictChatEngine(
            st.session_state.vector_store, 
            st.session_state.web_search
        )
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    if "processed_files" not in st.session_state:
        st.session_state.processed_files = set()

def main():
    initialize_session_state()
    
    st.title("🤖 Universal Document Intelligence Chatbot")
    st.markdown("Upload PDFs and ask questions! I'll search your documents first, then the web when needed.")
    
    # Sidebar
    with st.sidebar:
        st.header("📁 Document Management")
        
        uploaded_files = st.file_uploader(
            "Upload PDF Documents",
            type=["pdf"],
            accept_multiple_files=True,
            help="Upload multiple PDF files to build your knowledge base"
        )
        
        if uploaded_files:
            # Filter out already processed files
            new_files = [f for f in uploaded_files if f.name not in st.session_state.processed_files]
            
            if new_files and st.button("Process Documents", type="primary"):
                process_documents(new_files)
            
            if st.session_state.processed_files:
                st.subheader("✅ Processed Files")
                for filename in st.session_state.processed_files:
                    st.write(f"• {filename}")
        
        st.subheader("📊 Statistics")
        doc_count = st.session_state.vector_store.get_document_count()
        st.write(f"Documents in database: **{doc_count}**")
        st.write(f"Chat messages: **{len(st.session_state.messages)}**")
        
        # Debug info
        st.subheader("🔧 System Status")
        st.write(f"Vector Store: **{'✅ Ready' if st.session_state.vector_store.vector_store else '❌ Empty'}**")
        st.write(f"Web Search: **✅ Available**")
        st.write(f"Ollama: **{'✅ Connected' if st.session_state.chat_engine.ollama_available else '❌ Not Available'}**")
        
        if st.checkbox("Show Debug Details"):
            st.write("**Session State:**")
            st.json({
                "vector_store_initialized": st.session_state.vector_store.vector_store is not None,
                "web_search_available": True,
                "chat_engine_ollama": st.session_state.chat_engine.ollama_available,
                "message_count": len(st.session_state.messages),
                "processed_files_count": len(st.session_state.processed_files)
            })
        
        if doc_count > 0 and st.button("🗑️ Clear All Documents", type="secondary"):
            st.session_state.vector_store.clear_vector_store()
            st.session_state.messages = []
            st.session_state.chat_engine.clear_history()
            st.session_state.processed_files.clear()
            st.rerun()
    
    # Main chat area
    st.header("💬 Chat Interface")
    
    # Quick action buttons
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        if st.button("🧹 Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.chat_engine.clear_history()
            st.rerun()
    with col2:
        if st.button("🔍 Test Web Search", use_container_width=True):
            test_query = "What is machine learning?"
            if test_query not in [msg["content"] for msg in st.session_state.messages if msg["role"] == "user"]:
                st.session_state.messages.append({"role": "user", "content": test_query})
                st.rerun()
    with col3:
        if st.button("📚 Test Documents", use_container_width=True):
            test_query = "Tell me about Ramayana stories"
            if test_query not in [msg["content"] for msg in st.session_state.messages if msg["role"] == "user"]:
                st.session_state.messages.append({"role": "user", "content": test_query})
                st.rerun()
    with col4:
        if st.button("ℹ️ Help", use_container_width=True):
            st.info("""
            **How to use:**
            - Upload PDF documents first
            - Ask questions about your documents
            - System automatically uses web search when needed
            - View sources for each response
            """)
    
    # Display chat messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            
            if message.get("sources"):
                with st.expander("📚 View Sources"):
                    st.write(f"**Sources used:** {len(message['sources'])}")
                    
                    doc_sources = [s for s in message['sources'] if s['type'] == 'document']
                    web_sources = [s for s in message['sources'] if s['type'] == 'web']
                    
                    if doc_sources:
                        st.subheader("📄 Document Sources")
                        for source in doc_sources:
                            st.write(f"**File:** {source['filename']} (Page {source['page']})")
                            st.caption(f"**Preview:** {source['content_preview']}")
                            st.divider()
                    
                    if web_sources:
                        st.subheader("🌐 Web Sources")
                        for source in web_sources:
                            st.write(f"**Title:** {source['title']}")
                            if source['url'] and source['url'] != "No URL":
                                st.write(f"**URL:** {source['url']}")
                            st.caption(f"**Snippet:** {source['snippet']}")
                            st.divider()
    
    # Chat input
    if prompt := st.chat_input("Ask a question about your documents..."):
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Generate and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching documents and generating response..."):
                try:
                    response = st.session_state.chat_engine.generate_response(prompt)
                    
                    # Display the answer
                    st.markdown(response["answer"])
                    
                    # Display sources if available
                    if response["sources"]:
                        with st.expander("📚 Sources Used"):
                            st.write(f"**Document sources:** {response.get('document_count', 0)}")
                            st.write(f"**Web sources:** {response.get('web_result_count', 0)}")
                            
                            doc_sources = [s for s in response['sources'] if s['type'] == 'document']
                            web_sources = [s for s in response['sources'] if s['type'] == 'web']
                            
                            if doc_sources:
                                st.subheader("📄 From Your Documents")
                                for source in doc_sources:
                                    st.write(f"**File:** {source['filename']} (Page {source['page']})")
                                    st.caption(f"**Preview:** {source['content_preview']}")
                                    st.divider()
                            
                            if web_sources:
                                st.subheader("🌐 From Web Search")
                                for source in web_sources:
                                    st.write(f"**Title:** {source['title']}")
                                    if source['url'] and source['url'] != "No URL":
                                        st.write(f"**URL:** {source['url']}")
                                    st.caption(f"**Snippet:** {source['snippet']}")
                                    st.divider()
                    
                    # Add assistant message to chat history
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": response["answer"],
                        "sources": response["sources"]
                    })
                    
                except Exception as e:
                    error_msg = f"❌ Sorry, I encountered an error while processing your request. Please try again.\n\nError details: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": error_msg,
                        "sources": []
                    })

def process_documents(uploaded_files):
    processor = DocumentProcessor()
    
    with st.sidebar:
        progress_bar = st.progress(0)
        status_text = st.empty()
        results_container = st.empty()
        
        all_documents = []
        successful_files = []
        
        for i, uploaded_file in enumerate(uploaded_files):
            status_text.text(f"📄 Processing {uploaded_file.name}...")
            
            try:
                documents = processor.process_uploaded_file(uploaded_file)
                if documents:
                    all_documents.extend(documents)
                    successful_files.append(uploaded_file.name)
                    st.session_state.processed_files.add(uploaded_file.name)
                
                progress_bar.progress((i + 1) / len(uploaded_files))
                
            except Exception as e:
                st.error(f"Failed to process {uploaded_file.name}: {str(e)}")
        
        if all_documents:
            status_text.text("💾 Adding to database...")
            try:
                st.session_state.vector_store.add_documents(all_documents)
                
                # Show success message
                results_container.success(f"""
                ✅ **Processing Complete!**
                
                - Processed: **{len(successful_files)}** files
                - Created: **{len(all_documents)}** document chunks
                - Total in database: **{st.session_state.vector_store.get_document_count()}** chunks
                """)
                
                # Show file details
                with st.expander("📋 View Processed Files"):
                    for filename in successful_files:
                        st.write(f"✅ {filename}")
                
            except Exception as e:
                results_container.error(f"❌ Failed to add documents to database: {str(e)}")
        else:
            results_container.error("❌ No documents could be processed from the uploaded files.")
        
        progress_bar.empty()
        status_text.empty()

# Add some custom CSS for better styling
st.markdown("""
<style>
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .stChatMessage [data-testid="stMarkdownContainer"] {
        font-size: 1rem;
    }
    .stExpander {
        border: 1px solid #e0e0e0;
        border-radius: 0.5rem;
    }
    .stButton button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

if __name__ == "__main__":
    main()