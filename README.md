# Retrieval Augmented Generation (RAG)

Several companies and government agencies are increasingly trying to incorporate tools that can **retrieve, summarize, and understand large collections of documents** with ease. For example, an individual might be interested in learning about a specific section of a long document, and an intelligent system should be able to quickly find and explain that information.

One such approach is **Retrieval Augmented Generation (RAG)**.

## What is RAG?

RAG is a framework that connects **Large Language Models (LLMs)** with **external knowledge sources**, such as document repositories or databases. Instead of relying only on the model’s internal knowledge, RAG allows the system to retrieve relevant information from specified documents and use it to generate accurate and context-aware responses.




## How RAG Works

The working principle of RAG can be broken down into the following steps:

1. **Document Chunking**
   Large documents are split into smaller chunks (for example, paragraphs or fixed-size text blocks).

2. **Embedding Generation**
   Each chunk is converted into a numerical representation called an **embedding** using an **embedding model**. These embeddings capture the semantic meaning of the text.

3. **Vector Storage**
   The embeddings are stored in a **vector database**, which allows efficient similarity search.

4. **Query Encoding**
   When a user submits a query, the **same embedding model** converts the query into an embedding.

5. **Similarity Search**
   The vector database compares the query embedding with stored document embeddings and retrieves the most relevant chunks.

6. **LLM Response Generation**
   The retrieved text is passed to the LLM, which interprets it and generates a meaningful, natural-language response for the user.


![Flowchart of a RAG system](/image.png)

---

## Example: How an Embedding Model Works

**Original Text:**

> "The capital of France is Paris."

**Embedding Model Output (simplified):**

> `[0.12, -0.45, 0.88, ...]`

**User Query:**

> "What is the capital of France?"

**Query Embedding:**

> `[0.11, -0.47, 0.90, ...]`

Since both embeddings are semantically similar, the vector database retrieves the original text even though the wording is different.

---

## Why Do We Need an LLM?

At this stage, the embedding model only helps **retrieve relevant text**. It does not explain, summarize, or reason about the content.

If a user wants to:

* Understand the meaning of the retrieved text
* Ask follow-up questions
* Have a conversational interaction

The system needs an **LLM** to interpret the retrieved information and convert it into a meaningful response.

### Example

**Retrieved Text:**

> "RAG combines retrieval systems with generative models to improve factual accuracy."

**User Question:**

> "Why does RAG improve accuracy?"

**LLM Response:**

> "RAG improves accuracy because it retrieves verified information from external documents instead of relying only on the model’s memory, reducing hallucinations."

---

## Using APIs vs Open-Source Models in RAG Systems

When building a RAG system, organizations typically use **both an embedding model and an LLM**. There are two common approaches:

### 1. Using APIs (Cloud-Based Models)

Companies can use APIs from providers such as OpenAI.

**Example:**

* OpenAI Embeddings API for vector generation
* OpenAI GPT models for response generation

**Advantages:**

* High-quality, well-optimized models
* Easy to integrate
* Regular updates and improvements
* Strong ecosystem and documentation

**Disadvantages:**

* Requires internet access
* Ongoing API costs
* Data privacy concerns for sensitive documents

---

### 2. Using Open-Source Models (Offline / Self-Hosted)

Organizations can deploy open-source models locally.

**Example:**

* Embeddings: SentenceTransformers (e.g., `all-MiniLM`)
* LLMs: LLaMA, Mistral, Falcon

**Advantages:**

* Full control over data
* Can run offline
* No per-request API cost

**Disadvantages:**

* Setup and maintenance complexity
* Hardware requirements (GPUs)
* Fewer mature tools compared to API-based ecosystems

---

## Tooling Comparison

API-based solutions usually offer **more polished and production-ready tools**, including managed vector databases, monitoring, and scaling support.

Open-source solutions, while powerful, often require:

* More manual configuration
* Custom pipelines
* Deeper ML and infrastructure expertise

As a result, APIs are often preferred for rapid development, while open-source models are chosen when **data control, cost, or offline usage** is critical.

---

## How to Run This Program

This section explains how to set up and run both the **backend** and **frontend** of the project.

---

## Backend Setup

### 1. Install `uv`

`uv` is a fast Python package manager and virtual environment tool.

**Windows (PowerShell):**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

**macOS / Linux:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Verify installation:

```bash
uv --version
```

---

### 2. Navigate to the Backend Directory

```bash
cd backendllm
```

---

### 3. Create a Virtual Environment

```bash
uv venv
```

This will create a `.venv` directory inside the backend folder.

---

### 4. Activate the Virtual Environment

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

---
Remember to add the venv's python into VS code python interpreter
### 5. Install Dependencies

Install all required dependencies listed in `pyproject.toml`:

```bash
uv sync
```

---

### 6. Database Setup

This project uses **two databases**:

1. **MongoDB**

   * Stores user prompts and LLM responses

2. **Vector Database (Qdrant)**

   * Stores vector embeddings for document retrieval

#### a) Create the Local Vector Database

Run the CRUD script to initialize the Qdrant vector database:

```bash
python crud.py
```

This will create a local Qdrant collection used by the RAG system.

#### b) Convert Documents to Vectors

Use the vector conversion script to embed documents:

```bash
python Vectorconverter.py --file_path "/path/to/your/document.pdf"
```

**Notes:**

* PDF format is recommended
* The generated vectors will be stored locally in Qdrant

---

### 7. Run the Backend Server

Start the FastAPI backend:

```bash
uvicorn main:app
```

The backend should now be running at:

```
http://127.0.0.1:8000
```

---

## Frontend Setup

The frontend is built using **Vite + React**.

### 1. Install Vite + React

If not already installed:

```bash
npm create vite@latest
```

Follow the prompts and select **React**.

---

### 2. Navigate to the Frontend Directory

Open a new terminal window:

```bash
cd frontendllm
```

---

### 3. Install Dependencies

```bash
npm install
```

---

### 4. Run the Frontend

```bash
npm run dev
```

The frontend will be available at:

```
http://localhost:5173
```

---

## Final Notes

* Ensure MongoDB is running before starting the backend ( you can skip this part)
* Backend and frontend must run in **separate terminals**
* Update environment variables (API keys, DB URLs) as needed

---

## Conclusion

With both backend and frontend running, the RAG system is ready to retrieve documents, generate embeddings, and provide meaningful, conversational responses using LLMs.
