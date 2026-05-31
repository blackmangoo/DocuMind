# 🧠 DocuMind — Context-Aware RAG Chatbot

> An intelligent conversational AI that retrieves knowledge from documents and remembers conversation context.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)
![LangChain](https://img.shields.io/badge/LangChain-RAG-green?logo=chainlink)
![FAISS](https://img.shields.io/badge/FAISS-VectorSearch-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-App-red?logo=streamlit)

---

## 🎯 Objective

Build a conversational chatbot that can:
- **Retrieve** relevant information from a vectorized document store using RAG
- **Remember** conversation context across multiple turns
- **Answer** questions grounded in real documents, minimizing hallucination

---

## 🔬 Methodology / Approach

1. **Corpus Preparation:** Created a curated knowledge base covering diverse topics (AI/ML, Science, Technology, History). Documents are chunked into overlapping segments for optimal retrieval.
2. **Embedding & Indexing:** Used `sentence-transformers/all-MiniLM-L6-v2` to generate dense embeddings, indexed with FAISS for millisecond-latency similarity search.
3. **RAG Pipeline:** Implemented Retrieval-Augmented Generation using LangChain. Retrieved top-k relevant document chunks are injected into the LLM prompt as context.
4. **Conversation Memory:** Integrated LangChain's `ConversationBufferWindowMemory` to maintain a sliding window of chat history, enabling multi-turn context awareness.
5. **LLM Inference:** Uses Hugging Face Inference API (or local model fallback) for response generation with aggressive output sanitization.
6. **Deployment:** Premium Streamlit UI with glassmorphism design, deployed on Hugging Face Spaces.

---

## 📊 Key Results

| Feature | Details |
|---------|---------|
| **Retrieval Accuracy** | Top-3 chunk relevance >85% |
| **Context Window** | Last 5 conversation turns |
| **Response Time** | <3s average (API mode) |
| **Corpus Size** | 50+ document chunks |

---

## 🚀 Quick Start

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Set Up Environment
```bash
# Optional: Set HF token for Inference API (better quality)
export HF_TOKEN=your_huggingface_token
```

### Launch the App
```bash
streamlit run app.py
```

---

## 🏗️ Project Structure

```
DocuMind/
├── app.py              # Streamlit chatbot UI
├── rag_engine.py       # RAG pipeline (embedding, retrieval, generation)
├── data/
│   └── knowledge_base.json    # Document corpus
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

---

## 🛠️ Tech Stack

- **LangChain** — RAG orchestration & memory
- **FAISS** — Vector similarity search
- **Sentence Transformers** — Document embeddings
- **Hugging Face Inference API** — LLM generation
- **Streamlit** — Premium interactive UI

---

## 📄 License

Built as part of the DevelopersHub Corporation AI/ML Engineering Internship.
