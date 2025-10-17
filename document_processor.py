import PyPDF2
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentProcessor:
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len,
        )
    
    def process_uploaded_file(self, uploaded_file):
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        documents = []
        try:
            with open(temp_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text.strip():
                        doc = Document(
                            page_content=text,
                            metadata={
                                "source": uploaded_file.name,
                                "page": page_num + 1,
                                "filename": uploaded_file.name
                            }
                        )
                        documents.append(doc)
        except Exception as e:
            print(f"Error processing PDF: {str(e)}")
        
        if os.path.exists(temp_path):
            os.remove(temp_path)
        
        if documents:
            return self.text_splitter.split_documents(documents)
        return []