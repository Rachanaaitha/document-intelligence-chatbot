import ollama
from sentence_transformers import SentenceTransformer, util
import torch
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class StrictChatEngine:
    def __init__(self, vector_store, web_search):
        self.vector_store = vector_store
        self.web_search = web_search
        self.chat_history = []
        self.similarity_model = SentenceTransformer('all-MiniLM-L6-v2')
        self.ollama_available = self._check_ollama()
        logger.info(f"Ollama available: {self.ollama_available}")
    
    def _check_ollama(self):
        try:
            models = ollama.list()
            return True
        except Exception as e:
            logger.warning(f"Ollama not available: {e}")
            return False
    
    def generate_response(self, query: str, use_web_search: bool = None):
        """STRICTLY FOLLOWS: Documents → Web Search → Combine"""
        logger.info(f"🔍 Processing query: '{query}'")
        
        # STEP 1: Check query type FIRST
        query_type = self._classify_query_type(query)
        logger.info(f"📊 Query classified as: {query_type}")
        
        # STEP 2: Search documents first (REQUIREMENT)
        doc_results = self.vector_store.similarity_search(query, k=4)
        logger.info(f"📄 Found {len(doc_results)} document results")
        
        # STEP 3: FORCE web search for technical queries
        if query_type == "technical":
            logger.info("🎯 FORCING web search for technical query")
            use_web_search = True
        elif use_web_search is None:
            use_web_search = self._should_use_web_search(query, doc_results)
        
        logger.info(f"🌐 Web search decision: {use_web_search}")
        
        # STEP 4: Web search if needed
        web_results = []
        if use_web_search:
            logger.info("🚀 Triggering web search...")
            web_results = self.web_search.search(query, max_results=3)
            logger.info(f"✅ Found {len(web_results)} web results")
        
        # STEP 5: Generate response with STRICT separation
        response = self._generate_response_strict(query, query_type, doc_results, web_results, use_web_search)
        
        self.chat_history.append({
            "query": query,
            "response": response["answer"],
            "sources": response["sources"],
            "used_web_search": use_web_search
        })
        
        return response
    
    def _classify_query_type(self, query: str) -> str:
        """Classify query as technical, story, or general"""
        query_lower = query.lower()
        
        # TECHNICAL QUERIES - ALWAYS use web search
        technical_terms = [
            'what is', 'what are', 'define', 'explain', 'meaning of',
            'llm', 'ai', 'machine learning', 'artificial intelligence',
            'deep learning', 'neural network', 'chatgpt', 'gpt',
            'transformer', 'quantum computing', 'programming',
            'python', 'java', 'software', 'algorithm', 'data structure',
            'computer science', 'technology', 'aiml'
        ]
        
        if any(term in query_lower for term in technical_terms):
            return "technical"
        
        # STORY QUERIES - Use documents if available
        story_terms = [
            'arjuna', 'krishna', 'mahabharata', 'bhagavad gita', 'kurukshetra',
            'dilemma', 'duty', 'dharma', 'fight', 'battle', 'war',
            'story', 'teach', 'lesson', 'moral'
        ]
        
        if any(term in query_lower for term in story_terms):
            return "story"
        
        return "general"
    
    def _should_use_web_search(self, query: str, doc_results: list) -> bool:
        """Decide if web search should be used"""
        query_lower = query.lower()
        
        # ALWAYS use web for these patterns
        always_web = [
            'latest', 'current', '2024', '2025', 'today', 'now', 'recent',
            'trend', 'price', 'stock', 'market', 'news', 'update',
            'vs ', 'versus', 'compared to', 'alternative'
        ]
        
        if any(pattern in query_lower for pattern in always_web):
            return True
        
        # Check if documents are actually relevant
        if not self._are_documents_relevant(query, doc_results):
            return True
        
        return False
    
    def _are_documents_relevant(self, query: str, doc_results: list) -> bool:
        """Check if documents are actually relevant to the query"""
        if not doc_results:
            return False
        
        query_lower = query.lower()
        query_words = [word for word in query_lower.split() if len(word) > 3]
        
        for doc in doc_results:
            content_lower = doc.page_content.lower()
            # Check if document contains any significant query words
            if any(word in content_lower for word in query_words):
                return True
        
        return False
    
    def _generate_response_strict(self, query: str, query_type: str, doc_results: list, web_results: list, used_web_search: bool):
        """Generate response with strict separation"""
        
        # CASE 1: Technical query - ALWAYS use web if available
        if query_type == "technical" and web_results:
            web_preview = self._get_best_web_preview(web_results, query)
            return {
                "answer": f"🌐 **Based on web search:**\n\n{web_preview}",
                "sources": self._extract_sources([], web_results),
                "document_count": 0,
                "web_result_count": len(web_results)
            }
        
        # CASE 2: Story query with relevant documents
        if query_type == "story" and doc_results:
            doc_preview = self._get_relevant_document_preview(doc_results, query)
            return {
                "answer": f"📄 **Based on your documents:**\n\n{doc_preview}",
                "sources": self._extract_sources(doc_results, []),
                "document_count": len(doc_results),
                "web_result_count": 0
            }
        
        # CASE 3: Web search was used and we have results
        if used_web_search and web_results:
            web_preview = self._get_best_web_preview(web_results, query)
            return {
                "answer": f"🌐 **Based on web search:**\n\n{web_preview}",
                "sources": self._extract_sources([], web_results),
                "document_count": 0,
                "web_result_count": len(web_results)
            }
        
        # CASE 4: We have documents (fallback)
        if doc_results:
            doc_preview = self._get_relevant_document_preview(doc_results, query)
            return {
                "answer": f"📄 **Based on your documents:**\n\n{doc_preview}",
                "sources": self._extract_sources(doc_results, []),
                "document_count": len(doc_results),
                "web_result_count": 0
            }
        
        # CASE 5: No information found
        return {
            "answer": f"❌ I couldn't find specific information about \"{query}\" in your documents or through web search.",
            "sources": [],
            "document_count": 0,
            "web_result_count": 0
        }
    
    def _get_relevant_document_preview(self, doc_results: list, query: str) -> str:
        """Get relevant document content"""
        if not doc_results:
            return "No relevant content found"
        
        query_lower = query.lower()
        query_words = [word for word in query_lower.split() if len(word) > 3]
        
        # Find the most relevant sentence
        for doc in doc_results:
            sentences = doc.page_content.split('.')
            for sentence in sentences:
                sentence_lower = sentence.lower()
                if any(word in sentence_lower for word in query_words) and len(sentence.strip()) > 20:
                    return sentence.strip() + "."
        
        # Fallback to meaningful content
        for doc in doc_results:
            content = doc.page_content.strip()
            if len(content) > 50:
                return content[:200] + "..." if len(content) > 200 else content
        
        return doc_results[0].page_content[:150] + "..." if len(doc_results[0].page_content) > 150 else doc_results[0].page_content
    
    def _get_best_web_preview(self, web_results: list, query: str) -> str:
        """Get the best web preview"""
        if not web_results:
            return "No web information available"
        
        query_lower = query.lower()
        
        for result in web_results:
            snippet = result.get('snippet', '')
            if any(word in snippet.lower() for word in query_lower.split() if len(word) > 3):
                return snippet
        
        return web_results[0].get('snippet', 'Information from web search')
    
    def _extract_sources(self, doc_results: list, web_results: list):
        """Extract source information"""
        sources = []
        
        for doc in doc_results[:2]:
            sources.append({
                "type": "document",
                "filename": doc.metadata.get("filename", "Unknown"),
                "page": doc.metadata.get("page", "N/A"),
                "content_preview": doc.page_content[:100] + "..." if len(doc.page_content) > 100 else doc.page_content
            })
        
        for web_result in web_results[:2]:
            sources.append({
                "type": "web",
                "title": web_result.get("title", "No title"),
                "url": web_result.get("url", "No URL"),
                "snippet": web_result.get("snippet", "No description")[:100] + "..." if len(web_result.get("snippet", "")) > 100 else web_result.get("snippet", "No description")
            })
        
        return sources
    
    def clear_history(self):
        self.chat_history = []