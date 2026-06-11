# Naive RAG Assistant

This small RAG demo shows how to reduce hallucinations by combining document retrieval with a language model.

## What this project does

- Loads text from `knowledge.txt`
- Splits the content into chunks
- Embeds the chunks and stores them in a Chroma vector database
- Retrieves relevant chunks for a user query
- Uses a retrieval-augmented generation (RAG) chain to answer questions with context

## Why RAG?

Using a raw language model alone can lead to wrong answers, especially for recent or specific questions that are not in the model's training data. This project demonstrates how to ask a new recent question and avoid hallucination by retrieving relevant knowledge first.

## How to use

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Run the assistant:

```bash
python rag_assistant.py
```

3. Type a question and press Enter.
4. Type `exit` to quit.

## Notes

- The script uses `Ollama` as the LLM interface and `HuggingFaceEmbeddings` for embeddings.
- `knowledge.txt` is the source document used for retrieval.
- The vector database is stored in `./chroma_db`.
- A simple guardrail blocks queries with disallowed keywords like `hack`, `attack`, and `illegal`.

## Recommended workflow

- First try a question with an older model or without retrieval: the model may hallucinate or answer incorrectly.
- Then use this RAG method: the system retrieves relevant chunks from the knowledge base, which helps produce more accurate and grounded answers.

## Configuration

The `RAGConfig` class in `rag_assistant.py` controls:

- `chunk_size`
- `chunk_overlap`
- `embedding_model`
- `retrieval_k`
- `retriever_type`
- `persist_directory`
- `llm_model`
- `simulate_latency`
- `reset_db`

Feel free to adjust these values for your dataset and environment.
