import os
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

class VectorStoreManager:
    def __init__(self, persist_directory: str = "vector_store"):
        self.persist_directory = persist_directory
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store = None
        os.makedirs(persist_directory, exist_ok=True)
    
    def initialize_vector_store(self, documents=None):
        index_path = os.path.join(self.persist_directory, "index.faiss")
        
        if os.path.exists(index_path):
            try:
                self.vector_store = FAISS.load_local(
                    self.persist_directory, 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            except:
                if documents:
                    self.vector_store = FAISS.from_documents(documents, self.embeddings)
                    self.save_vector_store()
        elif documents:
            self.vector_store = FAISS.from_documents(documents, self.embeddings)
            self.save_vector_store()
    
    def add_documents(self, documents):
        if self.vector_store is None:
            self.initialize_vector_store(documents)
        else:
            self.vector_store.add_documents(documents)
            self.save_vector_store()
    
    def save_vector_store(self):
        if self.vector_store:
            self.vector_store.save_local(self.persist_directory)
    
    def similarity_search(self, query: str, k: int = 4):
        """Improved similarity search with better results"""
        if self.vector_store is None:
            return []
        
        # Try different search strategies
        results = self.vector_store.similarity_search(query, k=k)
        
        # If no good results, try with different parameters
        if not results or len(results[0].page_content.strip()) < 10:
            results = self.vector_store.similarity_search(query, k=k*2)
        
        return results[:k]  # Return only requested number
    
    def get_document_count(self):
        if self.vector_store is None:
            return 0
        return self.vector_store.index.ntotal
    
    def clear_vector_store(self):
        if os.path.exists(self.persist_directory):
            for file in os.listdir(self.persist_directory):
                os.remove(os.path.join(self.persist_directory, file))
        self.vector_store = None