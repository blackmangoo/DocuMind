"""
DocuMind — RAG Engine
=====================
Core retrieval-augmented generation pipeline using:
- Sentence Transformers for document embedding
- FAISS for vector similarity search
- Hugging Face Inference API for LLM generation
- Conversation memory for multi-turn context

All file paths use strict absolute pathing for HF Spaces compatibility.
"""

import os
import json
import re
import logging
from typing import List, Dict, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────
# Absolute Paths
# ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.abspath(os.path.join(BASE_DIR, "data"))
KB_PATH = os.path.abspath(os.path.join(DATA_DIR, "knowledge_base.json"))


# ──────────────────────────────────────────────────────────────
# Document Store
# ──────────────────────────────────────────────────────────────
class DocumentStore:
    """Manages loading, chunking, and storing documents."""

    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.chunks: List[Dict[str, str]] = []

    def load_knowledge_base(self, path: str = KB_PATH) -> None:
        """Load documents from JSON knowledge base."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for doc in data["documents"]:
            title = doc["title"]
            content = doc["content"]
            # Chunk by sentences for better retrieval
            doc_chunks = self._chunk_text(content, title)
            self.chunks.extend(doc_chunks)

        logger.info(f"Loaded {len(self.chunks)} chunks from {len(data['documents'])} documents")

    def _chunk_text(self, text: str, title: str) -> List[Dict[str, str]]:
        """Split text into overlapping word-level chunks."""
        words = text.split()
        chunks = []

        if len(words) <= self.chunk_size:
            chunks.append({"title": title, "content": text})
        else:
            for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
                chunk_words = words[i : i + self.chunk_size]
                if len(chunk_words) < 20:  # Skip very small trailing chunks
                    break
                chunk_text = " ".join(chunk_words)
                chunks.append({"title": title, "content": chunk_text})

        return chunks

    def get_texts(self) -> List[str]:
        """Get all chunk texts for embedding."""
        return [f"{c['title']}: {c['content']}" for c in self.chunks]


# ──────────────────────────────────────────────────────────────
# Embedding & Retrieval Engine
# ──────────────────────────────────────────────────────────────
class RetrievalEngine:
    """Embeds documents and performs FAISS-based similarity search."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.index = None
        self.documents: List[str] = []
        self.chunks_metadata: List[Dict] = []

    def initialize(self, document_store: DocumentStore) -> None:
        """Build the FAISS index from document store."""
        import faiss
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)

        self.documents = document_store.get_texts()
        self.chunks_metadata = document_store.chunks

        logger.info(f"Encoding {len(self.documents)} chunks...")
        embeddings = self.model.encode(
            self.documents,
            show_progress_bar=True,
            normalize_embeddings=True,
            batch_size=32,
        )
        embeddings = np.array(embeddings, dtype=np.float32)

        # Build FAISS index (Inner Product for cosine similarity with normalized vectors)
        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        logger.info(f"FAISS index built with {self.index.ntotal} vectors (dim={dimension})")

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Dict, float]]:
        """Search for the most relevant document chunks."""
        if self.model is None or self.index is None:
            raise RuntimeError("RetrievalEngine not initialized. Call initialize() first.")

        query_embedding = self.model.encode(
            [query], normalize_embeddings=True
        ).astype(np.float32)

        scores, indices = self.index.search(query_embedding, top_k)

        results = []
        for idx, score in zip(indices[0], scores[0]):
            if idx < len(self.chunks_metadata):
                results.append((self.chunks_metadata[idx], float(score)))

        return results


# ──────────────────────────────────────────────────────────────
# Conversation Memory
# ──────────────────────────────────────────────────────────────
class ConversationMemory:
    """Sliding window conversation memory."""

    def __init__(self, window_size: int = 5):
        self.window_size = window_size
        self.history: List[Dict[str, str]] = []

    def add_turn(self, role: str, content: str) -> None:
        """Add a conversation turn."""
        self.history.append({"role": role, "content": content})
        # Keep only the last N turns
        if len(self.history) > self.window_size * 2:
            self.history = self.history[-(self.window_size * 2) :]

    def get_context_string(self) -> str:
        """Format conversation history as a string for the prompt."""
        if not self.history:
            return "No previous conversation."

        lines = []
        for turn in self.history:
            role = "User" if turn["role"] == "user" else "Assistant"
            lines.append(f"{role}: {turn['content']}")
        return "\n".join(lines)

    def clear(self) -> None:
        """Clear conversation history."""
        self.history = []


# ──────────────────────────────────────────────────────────────
# Response Generator
# ──────────────────────────────────────────────────────────────
class ResponseGenerator:
    """Generates responses using HF Inference API or local fallback."""

    def __init__(self, hf_token: Optional[str] = None):
        self.hf_token = hf_token or os.environ.get("HF_TOKEN")
        self.api_available = False

        if self.hf_token:
            try:
                from huggingface_hub import InferenceClient
                self.client = InferenceClient(token=self.hf_token)
                self.api_available = True
                logger.info("HF Inference API initialized successfully")
            except Exception as e:
                logger.warning(f"Could not initialize HF API: {e}")
                self.api_available = False

    def generate(
        self,
        query: str,
        retrieved_context: str,
        conversation_history: str,
    ) -> str:
        """Generate a response using retrieved context and conversation history."""

        system_prompt = (
            "You are DocuMind, a helpful and knowledgeable AI assistant. "
            "Answer the user's question based on the provided context documents. "
            "If the context doesn't contain enough information to fully answer, "
            "say so honestly and provide what you can. Be concise and informative. "
            "Do not repeat the user's question back to them."
        )

        prompt = (
            f"### Context Documents:\n{retrieved_context}\n\n"
            f"### Conversation History:\n{conversation_history}\n\n"
            f"### Current Question:\n{query}\n\n"
            f"### Answer:"
        )

        if self.api_available:
            return self._generate_api(system_prompt, prompt)
        else:
            return self._generate_local(retrieved_context, query)

    def _generate_api(self, system_prompt: str, prompt: str) -> str:
        """Generate using HF Inference API."""
        try:
            response = self.client.text_generation(
                prompt=f"<s>[INST] <<SYS>>\n{system_prompt}\n<</SYS>>\n\n{prompt} [/INST]",
                model="mistralai/Mistral-7B-Instruct-v0.3",
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.15,
            )
            return self._clean_response(response)
        except Exception as e:
            logger.error(f"API generation failed: {e}")
            return self._generate_local("", "")

    def _generate_local(self, context: str, query: str) -> str:
        """Fallback: construct answer from retrieved context directly."""
        if not context.strip():
            return (
                "I don't have enough information in my knowledge base to answer that question. "
                "Could you try rephrasing, or ask about a topic covered in my documents?"
            )

        # Extract the most relevant sentences
        sentences = []
        for line in context.split("\n"):
            line = line.strip()
            if line and not line.startswith("Source:") and not line.startswith("["):
                for sent in re.split(r'(?<=[.!?])\s+', line):
                    if len(sent) > 20:
                        sentences.append(sent)

        if sentences:
            # Return the top relevant sentences as a coherent answer
            answer = " ".join(sentences[:5])
            return f"Based on my knowledge base: {answer}"
        else:
            return (
                "I found some related documents but couldn't extract a clear answer. "
                "Please try rephrasing your question."
            )

    def _clean_response(self, text: str) -> str:
        """Aggressive cleanup of LLM output artifacts — per Phase 1 rules."""
        # Remove common hallucinated role prefixes
        text = re.sub(r"^(Assistant|AI|Bot|DocuMind|User|Human)\s*:\s*", "", text, flags=re.IGNORECASE)
        # Remove instruction artifacts
        text = re.sub(r"\[/?INST\]", "", text)
        text = re.sub(r"<</?SYS>>", "", text)
        text = re.sub(r"<s>|</s>", "", text)
        # Remove repeated question echo
        text = re.sub(r"^###.*?(?=\n|$)", "", text, flags=re.MULTILINE)
        # Clean up whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = text.strip()

        if not text:
            return "I'm sorry, I couldn't generate a proper response. Please try again."

        return text


# ──────────────────────────────────────────────────────────────
# Main RAG Pipeline
# ──────────────────────────────────────────────────────────────
class DocuMindRAG:
    """Complete RAG pipeline combining retrieval, memory, and generation."""

    def __init__(self, hf_token: Optional[str] = None):
        self.doc_store = DocumentStore(chunk_size=300, chunk_overlap=50)
        self.retriever = RetrievalEngine()
        self.memory = ConversationMemory(window_size=5)
        self.generator = ResponseGenerator(hf_token=hf_token)

    def initialize(self) -> None:
        """Load documents and build the index."""
        self.doc_store.load_knowledge_base()
        self.retriever.initialize(self.doc_store)

    def ask(self, query: str) -> Dict:
        """Process a query through the full RAG pipeline."""
        # 1. Retrieve relevant documents
        search_results = self.retriever.search(query, top_k=3)

        # 2. Build context from retrieved chunks
        context_parts = []
        sources = []
        for chunk, score in search_results:
            context_parts.append(f"[Source: {chunk['title']}]\n{chunk['content']}")
            sources.append({"title": chunk["title"], "score": round(score, 3)})

        retrieved_context = "\n\n".join(context_parts)

        # 3. Get conversation history
        conv_history = self.memory.get_context_string()

        # 4. Generate response
        response = self.generator.generate(query, retrieved_context, conv_history)

        # 5. Update memory
        self.memory.add_turn("user", query)
        self.memory.add_turn("assistant", response)

        return {
            "response": response,
            "sources": sources,
            "num_chunks_retrieved": len(search_results),
        }

    def clear_memory(self) -> None:
        """Clear conversation memory."""
        self.memory.clear()
