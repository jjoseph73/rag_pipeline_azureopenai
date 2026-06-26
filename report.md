# Project Report: RAG Pipeline Using PDF Chunking and Retrieval

**Student:** [Your Name]
**Date:** [Date]
**Course:** [Course Name]

---

## 1. Introduction

### Project Objective
This project builds a Retrieval-Augmented Generation (RAG) pipeline that allows users to ask natural language questions and receive answers grounded in the content of uploaded PDF documents.

### Relevance of RAG
Traditional language models generate answers based solely on their training data, which can be outdated or lack domain-specific knowledge. RAG addresses this by:
- Retrieving relevant context from a private document collection at query time
- Passing that context to the LLM to generate a grounded, accurate response
- Enabling use of proprietary documents without retraining the model

This makes RAG ideal for enterprise document assistants, knowledge bases, and support tools.

---

## 2. Implementation Overview

### Tools and Libraries Used
| Tool | Purpose |
|---|---|
| Python 3.12 | Core programming language |
| LangChain | Orchestration of loaders, splitters, chains |
| PyPDFLoader | Extracting text from PDF files |
| RecursiveCharacterTextSplitter | Splitting documents into chunks |
| Azure OpenAI (text-embedding-ada-002) | Generating vector embeddings |
| Azure OpenAI (GPT-4o / GPT-35-Turbo) | Generating answers from retrieved context |
| FAISS | Local vector database for similarity search |
| python-dotenv | Secure credential management |

### Pipeline Summary
```
PDF Files
   │
   ▼
PyPDFLoader  ──► Raw Document Pages
   │
   ▼
RecursiveCharacterTextSplitter  ──► Chunks (500 chars, 50 overlap)
   │
   ▼
AzureOpenAIEmbeddings  ──► Vector representations
   │
   ▼
FAISS Vectorstore  ──► Indexed, searchable store
   │
   ▼
User Query  ──► Similarity Search  ──► Top-k Chunks
   │
   ▼
AzureChatOpenAI (RetrievalQA)  ──► Final Answer
```

### Documents Used
1. [Document 1 name and brief description]
2. [Document 2 name and brief description]
3. [Document 3 name and brief description]

---

## 3. Metrics

> Fill in after running the notebook.

| Metric | Value |
|---|---|
| PDFs loaded | |
| Total pages | |
| Total chunks created | |
| Average chunk size | characters |
| Min chunk size | characters |
| Max chunk size | characters |

### Sample Query and Output

**Query:**
> [Paste your query here]

**Top Retrieved Chunk:**
```
[Paste the top matching chunk here]
```

**Generated Answer:**
> [Paste the LLM answer here]

---

## 4. Conclusion

### Insights Gained
- [What did you learn about chunking strategies?]
- [How did retrieval quality vary across documents?]
- [What surprised you about the RAG pipeline?]

### Issues Faced
- [Any errors or challenges encountered and how they were resolved]

### Possible Improvements
- Experiment with larger/smaller chunk sizes to improve retrieval precision
- Use a reranker model (e.g. Cohere Rerank) to improve top-k result quality
- Add a chat history component to support multi-turn conversations
- Swap FAISS for a managed vector DB (e.g. Azure AI Search) for production use
