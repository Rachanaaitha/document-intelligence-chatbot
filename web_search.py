from duckduckgo_search import DDGS
import logging

logger = logging.getLogger(__name__)

class WebSearch:
    def __init__(self):
        self.ddgs = DDGS()
    
    def search(self, query: str, max_results: int = 3):
        try:
            logger.info(f"🔍 Performing web search for: '{query}'")
            
            # Get more results to filter
            results = list(self.ddgs.text(query, max_results=max_results + 5))
            logger.info(f"📊 Raw web results: {len(results)}")
            
            filtered_results = []
            
            for result in results:
                if self._is_quality_result(query, result):
                    filtered_results.append({
                        "title": result.get('title', 'No Title'),
                        "url": result.get('href', 'No URL'),
                        "snippet": result.get('body', 'No description available')
                    })
                    
                    if len(filtered_results) >= max_results:
                        break
            
            logger.info(f"✅ Quality filtered results: {len(filtered_results)}")
            return filtered_results
            
        except Exception as e:
            logger.error(f"❌ Web search error: {str(e)}")
            return []
    
    def _is_quality_result(self, query: str, result: dict) -> bool:
        """Filter for quality results only"""
        title = result.get('title', '').lower()
        snippet = result.get('body', '').lower()
        url = result.get('href', '').lower()
        
        content = f"{title} {snippet} {url}"
        
        # 🚫 Exclude low-quality sources
        exclude_patterns = [
            'youtube', 'login', 'sign in', 'password', 'signup', 'register',
            'download', 'click here', 'subscribe', 'advertisement',
            'amdal', 'mybidfood', 'python script', 'stack overflow'
        ]
        
        if any(pattern in content for pattern in exclude_patterns):
            return False
        
        # ✅ Must contain query words
        query_words = [word for word in query.lower().split() if len(word) > 2]
        if not any(word in content for word in query_words):
            return False
        
        # ✅ Quality checks
        if len(snippet.strip()) < 20:
            return False
        
        return True