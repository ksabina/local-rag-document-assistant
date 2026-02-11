# Local Document AI Assistant (RAG + Llama 3)

This project is a small local AI assistant that can read a document and answer questions about it.

Instead of sending files to a cloud AI service, everything runs on your own machine using a local language model. The system searches the document for relevant information and then generates an answer based only on that content.

I built this as part of my MS in Artificial Intelligence (Machine Learning concentration) and extended it to better understand how real LLM applications actually work.

---

## What it does

* Upload a text/PDF document
* Ask questions in plain English
* The AI retrieves relevant sections
* Generates an answer grounded in the document

The model does not use internet knowledge — it first reads the file, then explains it.

---

## Tech Used

* Python
* LangChain
* Llama 3 (via Ollama)
* Sentence-Transformers (embeddings)
* Chroma vector database

---

## Setup

### 1. Install Ollama

https://ollama.com

Then download the model:

```bash
ollama pull llama3
```

### 2. Clone the repo


### 3. Create environment (recommended)

**Mac/Linux**

```bash
python -m venv venv
source venv/bin/activate
```

**Windows**

```bash
python -m venv venv
venv\Scripts\activate
```

### 4. Install requirements

```bash
pip install -r requirements.txt
```

---

## Run the program

Start Ollama:

```bash
ollama run llama3
```

Then run:

```bash
python main.py
```

Add your document to the project folder (or update the path in `main.py`) and start asking questions.

---

## Notes

This is a proof-of-concept project meant to understand Retrieval-Augmented Generation (RAG).
The dataset is small, but the same pipeline works for larger document collections.

---

## Author

Sabina Koirala
MS Artificial Intelligence (ML) — Expected Dec 2027
