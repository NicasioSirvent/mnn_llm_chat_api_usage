# RAG (Retrieval-Augmented Generation) with MnnLlmChat API

This guide provides practical examples of implementing Retrieval-Augmented Generation (RAG) systems that consume the API from MnnLlmChat Android application. RAG combines the power of LLMs with external knowledge sources to provide more accurate and contextually relevant responses.

## What is RAG?

Retrieval-Augmented Generation (RAG) is a technique that enhances language models by retrieving relevant documents or information from external knowledge sources before generating a response. This allows the model to provide more accurate, factual, and up-to-date information.

## Setting Up RAG with MnnLlmChat API

To use RAG with MnnLlmChat API, you'll need to implement a system that retrieves relevant information and then sends it to the MnnLlmChat API for response generation.

### Basic RAG Implementation

Here's a basic example of a RAG system that consumes the MnnLlmChat API:

```python
import requests
import json
from typing import List, Dict, Any
from dataclasses import dataclass
import re

@dataclass
class Document:
    id: str
    content: str
    metadata: Dict[str, Any] = None

class SimpleDocumentStore:
    """Simple in-memory document store for demonstration"""
    
    def __init__(self):
        self.documents: List[Document] = []
        
    def add_document(self, doc: Document):
        """Add a document to the store"""
        self.documents.append(doc)
    
    def search(self, query: str, top_k: int = 5) -> List[Document]:
        """Simple keyword-based search"""
        # In a real implementation, this would use vector similarity or other advanced search
        query_lower = query.lower()
        results = []
        
        for doc in self.documents:
            if query_lower in doc.content.lower():
                results.append(doc)
        
        # Return top_k results
        return results[:top_k]

class MnnLlmChatRAGClient:
    """RAG client that consumes the MnnLlmChat API"""
    
    def __init__(self, base_url: str = "http://localhost:8000", top_k: int = 3):
        """
        Initialize RAG client for MnnLlmChat API
        :param base_url: Base URL for the MnnLlmChat API server
        :param top_k: Number of documents to retrieve
        """
        self.base_url = base_url
        self.top_k = top_k
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        self.document_store = SimpleDocumentStore()
        
    def add_knowledge_documents(self, documents: List[Dict[str, str]]):
        """Add documents to the knowledge base"""
        for i, doc_data in enumerate(documents):
            doc = Document(
                id=f"doc_{i}",
                content=doc_data["content"],
                metadata=doc_data.get("metadata", {})
            )
            self.document_store.add_document(doc)
    
    def retrieve_documents(self, query: str) -> List[Document]:
        """Retrieve relevant documents based on the query"""
        return self.document_store.search(query, top_k=self.top_k)
    
    def generate_response_with_rag(self, query: str, max_new_tokens: int = 200, temperature: float = 0.7) -> str:
        """Generate a response using RAG (retrieval + generation)"""
        # Step 1: Retrieve relevant documents
        retrieved_docs = self.retrieve_documents(query)
        
        # Step 2: Format the context from retrieved documents
        context = ""
        if retrieved_docs:
            context = "Relevant information:\n"
            for i, doc in enumerate(retrieved_docs):
                context += f"[{i+1}] {doc.content}\n"
            context += "\n"
        
        # Step 3: Create prompt with context
        prompt = f"{context}Question: {query}\n\nPlease answer based on the provided information, and be concise and accurate.\n\nAnswer:"
        
        # Step 4: Call the MnnLlmChat API
        url = f"{self.base_url}/generate"
        payload = {
            "prompt": prompt,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.9
        }
        
        try:
            response = self.session.post(url, json=payload, timeout=300)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")
            
        except requests.exceptions.RequestException as e:
            print(f"Error communicating with MnnLlmChat API: {e}")
            return "Error: Could not generate response"
    
    def chat_with_rag(self, messages: List[Dict[str, str]], max_new_tokens: int = 200, temperature: float = 0.7) -> str:
        """Conduct a chat conversation using RAG"""
        # Extract the user's question from the last message
        user_query = ""
        for msg in reversed(messages):
            if msg["role"] == "user":
                user_query = msg["content"]
                break
        
        # Retrieve relevant documents
        retrieved_docs = self.retrieve_documents(user_query)
        
        # Format context from retrieved documents
        context = ""
        if retrieved_docs:
            context = "Relevant information:\n"
            for i, doc in enumerate(retrieved_docs):
                context += f"[{i+1}] {doc.content}\n"
            context += "\n"
        
        # Format chat history with context
        formatted_history = ""
        for msg in messages:
            role = msg["role"].capitalize()
            content = msg["content"]
            formatted_history += f"{role}: {content}\n"
        
        # Create prompt with context
        prompt = f"{context}{formatted_history}Assistant:"
        
        # Call the MnnLlmChat API
        url = f"{self.base_url}/generate"
        payload = {
            "prompt": prompt,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.9
        }
        
        try:
            response = self.session.post(url, json=payload, timeout=300)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")
            
        except requests.exceptions.RequestException as e:
            print(f"Error communicating with MnnLlmChat API: {e}")
            return "Error: Could not generate response"

# Example usage
def main():
    # Initialize the RAG client
    base_url = "http://<android_device_ip>:8000"  # Replace with the actual device IP
    rag_client = MnnLlmChatRAGClient(base_url, top_k=3)
    
    # Add some sample documents to the knowledge base
    sample_documents = [
        {
            "content": "Quantum computing is a type of computation that harnesses the collective properties of quantum states, such as superposition, interference, and entanglement, to perform calculations.",
            "metadata": {"source": "quantum_physics_textbook", "topic": "quantum_computing"}
        },
        {
            "content": "Machine learning is a method of data analysis that automates analytical model building. It is a branch of artificial intelligence based on the idea that systems can learn from data, identify patterns and make decisions with minimal human intervention.",
            "metadata": {"source": "ml_introduction", "topic": "machine_learning"}
        },
        {
            "content": "The Python programming language was created by Guido van Rossum and first released in 1991. It emphasizes code readability and its syntax allows programmers to express concepts in fewer lines of code than possible in languages such as C++ or Java.",
            "metadata": {"source": "python_history", "topic": "programming"}
        }
    ]
    
    rag_client.add_knowledge_documents(sample_documents)
    
    # Example 1: Simple query with RAG
    response = rag_client.generate_response_with_rag(
        "What is quantum computing?",
        max_new_tokens=100
    )
    print("RAG Response:", response)
    
    # Example 2: Chat conversation with RAG
    chat_messages = [
        {
            "role": "user",
            "content": "What is quantum computing?"
        }
    ]
    
    chat_response = rag_client.chat_with_rag(chat_messages, max_new_tokens=150)
    print("Chat RAG Response:", chat_response)

if __name__ == "__main__":
    main()
```

## Advanced RAG with Semantic Search

Here's a more advanced RAG implementation that uses semantic search for better document retrieval:

```python
import requests
import json
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@dataclass
class SemanticDocument:
    id: str
    content: str
    embedding: List[float] = None  # Placeholder for semantic embedding
    metadata: Dict[str, Any] = None

class SemanticDocumentStore:
    """Document store with semantic search capabilities"""
    
    def __init__(self):
        self.documents: List[SemanticDocument] = []
        self.vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
        self.tfidf_matrix = None
    
    def add_document(self, doc: SemanticDocument):
        """Add a document to the store"""
        self.documents.append(doc)
        # Rebuild the TF-IDF matrix
        self._rebuild_tfidf_matrix()
    
    def _rebuild_tfidf_matrix(self):
        """Rebuild the TF-IDF matrix for semantic search"""
        if not self.documents:
            self.tfidf_matrix = None
            return
            
        contents = [doc.content for doc in self.documents]
        self.tfidf_matrix = self.vectorizer.fit_transform(contents)
    
    def search(self, query: str, top_k: int = 5) -> List[SemanticDocument]:
        """Semantic search using TF-IDF and cosine similarity"""
        if not self.documents or self.tfidf_matrix is None:
            return []
        
        # Transform the query using the same vectorizer
        query_vector = self.vectorizer.transform([query])
        
        # Calculate cosine similarities
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Get top-k document indices
        top_indices = similarities.argsort()[-top_k:][::-1]
        
        # Return the top documents
        results = []
        for idx in top_indices:
            if similarities[idx] > 0:  # Only include documents with similarity > 0
                results.append(self.documents[idx])
        
        return results

class AdvancedRAGClient:
    """Advanced RAG client with semantic search capabilities"""
    
    def __init__(self, base_url: str = "http://localhost:8000", top_k: int = 3):
        """
        Initialize advanced RAG client for MnnLlmChat API
        :param base_url: Base URL for the MnnLlmChat API server
        :param top_k: Number of documents to retrieve
        """
        self.base_url = base_url
        self.top_k = top_k
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        self.document_store = SemanticDocumentStore()
        
    def add_knowledge_documents(self, documents: List[Dict[str, str]]):
        """Add documents to the knowledge base"""
        for i, doc_data in enumerate(documents):
            doc = SemanticDocument(
                id=f"doc_{i}",
                content=doc_data["content"],
                metadata=doc_data.get("metadata", {})
            )
            self.document_store.add_document(doc)
    
    def retrieve_documents(self, query: str) -> List[SemanticDocument]:
        """Retrieve relevant documents using semantic search"""
        return self.document_store.search(query, top_k=self.top_k)
    
    def generate_rag_response(self, query: str, instruction: str = "", max_new_tokens: int = 200, temperature: float = 0.7) -> str:
        """Generate a response using advanced RAG"""
        # Retrieve relevant documents
        retrieved_docs = self.retrieve_documents(query)
        
        # Format context from retrieved documents
        context = "Reference Information:\n"
        doc_sources = []
        
        for i, doc in enumerate(retrieved_docs):
            context += f"Document {i+1}: {doc.content}\n"
            if doc.metadata and "source" in doc.metadata:
                doc_sources.append(f"[{i+1}] {doc.metadata['source']}")
        
        # Add source information
        if doc_sources:
            context += f"\nSources: {', '.join(doc_sources)}\n"
        
        # Create prompt with context and instruction
        prompt = f"{context}\n"
        if instruction:
            prompt += f"Instruction: {instruction}\n"
        prompt += f"Question: {query}\n\nBased on the reference information provided, please answer the question concisely and accurately. If the information is not sufficient, please state that.\n\nAnswer:"
        
        # Call the MnnLlmChat API
        url = f"{self.base_url}/generate"
        payload = {
            "prompt": prompt,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.9
        }
        
        try:
            response = self.session.post(url, json=payload, timeout=300)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")
            
        except requests.exceptions.RequestException as e:
            print(f"Error communicating with MnnLlmChat API: {e}")
            return "Error: Could not generate response"
    
    def health_check(self) -> bool:
        """Check if the MnnLlmChat API is accessible"""
        try:
            response = self.session.get(f"{self.base_url}/health", timeout=10)
            return response.status_code == 200
        except:
            return False

# Example usage
def main():
    # Initialize the advanced RAG client
    base_url = "http://<android_device_ip>:8000"  # Replace with the actual device IP
    rag_client = AdvancedRAGClient(base_url, top_k=3)
    
    # Health check
    if not rag_client.health_check():
        print("MnnLlmChat API is not accessible")
        return
    
    # Add sample documents to the knowledge base
    sample_documents = [
        {
            "content": "The theory of relativity was developed by Albert Einstein. It includes both special and general relativity, which revolutionized the understanding of space, time, and gravity.",
            "metadata": {"source": "physics_einstein", "topic": "relativity"}
        },
        {
            "content": "The human brain contains approximately 86 billion neurons. These neurons form complex networks that enable thought, memory, and consciousness.",
            "metadata": {"source": "neuroscience_facts", "topic": "brain"}
        },
        {
            "content": "Climate change refers to long-term shifts in global temperatures and weather patterns. While climate changes naturally, since the 1800s, human activities have been the main driver of climate change, primarily due to burning fossil fuels.",
            "metadata": {"source": "climate_science", "topic": "climate"}
        }
    ]
    
    rag_client.add_knowledge_documents(sample_documents)
    
    # Example: Advanced RAG query
    response = rag_client.generate_rag_response(
        query="What did Einstein develop that changed our understanding of space and time?",
        instruction="Provide a concise answer based only on the reference information.",
        max_new_tokens=150
    )
    
    print("Advanced RAG Response:", response)

if __name__ == "__main__":
    main()
```

## RAG with Chunked Documents

For large documents, it's often better to chunk them before indexing:

```python
import requests
import json
from typing import List, Dict, Any
from dataclasses import dataclass
import re

@dataclass
class ChunkedDocument:
    id: str
    content: str
    source_doc_id: str
    chunk_idx: int
    metadata: Dict[str, Any] = None

class ChunkedDocumentStore:
    """Document store that handles chunked documents"""
    
    def __init__(self, chunk_size: int = 200):
        self.documents: List[ChunkedDocument] = []
        self.chunk_size = chunk_size  # Number of characters per chunk
    
    def add_document(self, doc_id: str, content: str, metadata: Dict[str, Any] = None):
        """Add a document and automatically chunk it"""
        # Split content into chunks
        chunks = self._chunk_text(content)
        
        for idx, chunk in enumerate(chunks):
            chunk_doc = ChunkedDocument(
                id=f"{doc_id}_chunk_{idx}",
                content=chunk,
                source_doc_id=doc_id,
                chunk_idx=idx,
                metadata=metadata
            )
            self.documents.append(chunk_doc)
    
    def _chunk_text(self, text: str) -> List[str]:
        """Simple text chunking by character count"""
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            if end < len(text):
                # Try to break at sentence boundary
                while end < len(text) and text[end] not in '.!?':
                    end += 1
                if end >= len(text):
                    end = start + self.chunk_size
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            start = end + 1  # Skip past the sentence ending punctuation
        
        return chunks
    
    def search(self, query: str, top_k: int = 5) -> List[ChunkedDocument]:
        """Simple keyword-based search on chunks"""
        query_lower = query.lower()
        results = []
        
        for doc in self.documents:
            if query_lower in doc.content.lower():
                results.append(doc)
        
        # Return top_k results
        return results[:top_k]

class ChunkedRAGClient:
    """RAG client that works with chunked documents"""
    
    def __init__(self, base_url: str = "http://localhost:8000", top_k: int = 3):
        """Initialize chunked RAG client"""
        self.base_url = base_url
        self.top_k = top_k
        self.session = requests.Session()
        self.session.headers.update({'Content-Type': 'application/json'})
        self.document_store = ChunkedDocumentStore(chunk_size=300)
    
    def add_document(self, doc_id: str, content: str, metadata: Dict[str, Any] = None):
        """Add a document to be automatically chunked and stored"""
        self.document_store.add_document(doc_id, content, metadata)
    
    def retrieve_chunks(self, query: str) -> List[ChunkedDocument]:
        """Retrieve relevant document chunks"""
        return self.document_store.search(query, top_k=self.top_k)
    
    def generate_chunked_rag_response(self, query: str, max_new_tokens: int = 200, temperature: float = 0.7) -> str:
        """Generate response using chunked RAG"""
        # Retrieve relevant chunks
        retrieved_chunks = self.retrieve_chunks(query)
        
        # Group chunks by source document to avoid repetition
        grouped_chunks = {}
        for chunk in retrieved_chunks:
            source_id = chunk.source_doc_id
            if source_id not in grouped_chunks:
                grouped_chunks[source_id] = []
            grouped_chunks[source_id].append(chunk)
        
        # Format context from chunks
        context = "Reference Information:\n"
        for i, (source_id, chunks) in enumerate(grouped_chunks.items()):
            context += f"\nDocument {i+1}:\n"
            for chunk in chunks:
                context += f"- {chunk.content}\n"
        
        # Create prompt
        prompt = f"{context}\n\nQuestion: {query}\n\nBased on the provided information, please answer the question comprehensively and accurately.\n\nAnswer:"
        
        # Call the MnnLlmChat API
        url = f"{self.base_url}/generate"
        payload = {
            "prompt": prompt,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 0.9
        }
        
        try:
            response = self.session.post(url, json=payload, timeout=300)
            response.raise_for_status()
            
            result = response.json()
            return result.get("response", "")
            
        except requests.exceptions.RequestException as e:
            print(f"Error communicating with MnnLlmChat API: {e}")
            return "Error: Could not generate response"

# Example with chunked documents
def main():
    # Initialize the chunked RAG client
    base_url = "http://<android_device_ip>:8000"  # Replace with the actual device IP
    chunked_rag_client = ChunkedRAGClient(base_url, top_k=5)
    
    # Add a longer document
    long_document = """
    Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to the natural intelligence displayed by humans and animals. Leading AI textbooks define the field as the study of "intelligent agents": any device that perceives its environment and takes actions that maximize its chance of successfully achieving its goals.
    
    Colloquially, the term "artificial intelligence" is often used to describe machines that mimic "cognitive" functions that humans associate with the human mind, such as "learning" and "problem solving". As machines become increasingly capable, tasks considered to require "intelligence" are often removed from the definition of AI, a phenomenon known as the AI effect. A quip in Tesler's Theorem says "AI is whatever hasn't been done yet."
    
    Modern machine learning techniques are at the heart of AI. Problems for AI applications include reasoning, knowledge representation, planning, learning, natural language processing, perception, and the ability to move and manipulate objects. General intelligence is among the field's long-term goals. Approaches include statistical methods, computational intelligence, and traditional symbolic AI. Many tools are used in AI, including versions of search and mathematical optimization, artificial neural networks, and methods based on statistics, probability and economics.
    """
    
    chunked_rag_client.add_document(
        doc_id="ai_introduction",
        content=long_document,
        metadata={"title": "Introduction to AI", "category": "computer_science"}
    )
    
    # Query about AI
    response = chunked_rag_client.generate_chunked_rag_response(
        "What is artificial intelligence?",
        max_new_tokens=200
    )
    
    print("Chunked RAG Response:", response)

if __name__ == "__main__":
    main()
```

## Best Practices for RAG with MnnLlmChat

1. **Document Preprocessing**: Clean and preprocess your documents before adding them to the knowledge base
2. **Chunking Strategy**: Use an appropriate chunking strategy based on your document types
3. **Relevance Scoring**: Implement proper relevance scoring for retrieved documents
4. **Context Management**: Be mindful of context length when combining retrieved documents
5. **API Error Handling**: Implement robust error handling for API communications
6. **Caching**: Consider implementing caching for frequently accessed documents
7. **Evaluation**: Evaluate your RAG system's performance regularly

RAG systems enable powerful knowledge-augmented responses by combining external information with the capabilities of MnnLlmChat. This approach provides more accurate, factual, and up-to-date responses compared to relying solely on the model's pre-trained knowledge.