import os
import time
import shutil
from dataclasses import dataclass

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain.chains import RetrievalQA


# ===============================
#  CONFIG
# ===============================

@dataclass
class RAGConfig:
    chunk_size: int = 50
    chunk_overlap: int = 50
    embedding_model: str = "all-MiniLM-L6-v2"
    retrieval_k: int = 3
    retriever_type: str = "similarity"
    persist_directory: str = "./chroma_db"
    llm_model: str = "llama3"
    simulate_latency: bool = False
    reset_db: bool = True   #  delete DB every run (for clean demo)


# ===============================
# Guardrails
# ===============================

def input_guardrail(query: str) -> bool:
    blocked_keywords = ["hack", "attack", "illegal"]
    return not any(word in query.lower() for word in blocked_keywords)


def output_guardrail(response: str) -> str:
    if "I don't know" in response:
        return "The system could not confidently answer."
    return response


# ===============================
#  Load + Chunk
# ===============================

def load_and_chunk_documents(config: RAGConfig, file_path: str):
    loader = TextLoader(file_path)
    documents = loader.load()

    print(f"\n📄 Loaded file: {os.path.basename(file_path)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap
    )

    chunks = splitter.split_documents(documents)

    print(f"\n Total chunks: {len(chunks)}")

    # 🔹 Show all chunks
    for i, chunk in enumerate(chunks):
        print(f"\n🔹 Chunk {i+1}:")
        print(chunk.page_content)
        print("-" * 50)

    return chunks


# ===============================
#  Show Embeddings
# ===============================

def show_embeddings(embeddings_model, chunks):
    print("\n Generating embeddings...\n")

    texts = [chunk.page_content for chunk in chunks]
    vectors = embeddings_model.embed_documents(texts)

    for i, vec in enumerate(vectors):
        print(f"\n Chunk {i+1}:")
        print(texts[i])

        print(f"🔢 Vector (first 8 values): {vec[:8]}")
        print(f"📏 Dimension: {len(vec)}")
        print("-" * 50)

    return vectors


# ===============================
#   Vector Store
# ===============================

def create_vector_store(config: RAGConfig, chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name=config.embedding_model
    )

    #  Reset DB (clean demo)
    if config.reset_db and os.path.exists(config.persist_directory):
        shutil.rmtree(config.persist_directory)

    # 🔹 Show embeddings BEFORE storing
    show_embeddings(embeddings, chunks)

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=config.persist_directory
    )

    vector_store.persist()

    print("\n Vector DB created")

    # 🔹 Show stored data
    data = vector_store.get(include=["documents", "embeddings"])

    print(f"\n Total stored vectors: {len(data['documents'])}")

    for i in range(len(data["documents"])):
        print(f"\n📌 Stored Doc {i+1}:")
        print(data["documents"][i])

        print(f"🔢 Stored Vector preview: {data['embeddings'][i][:5]}")
        print("-" * 50)

    return vector_store


# ===============================
# 🔎 Retriever
# ===============================

def create_retriever(config: RAGConfig, vector_store):
    retriever = vector_store.as_retriever(
        search_type="mmr" if config.retriever_type == "mmr" else "similarity",
        search_kwargs={"k": config.retrieval_k}
    )

    print(f"\n🔎 Retriever ready (top_k={config.retrieval_k})")

    return retriever


# ===============================
# 🤖 RAG Chain
# ===============================

def create_rag_chain(config: RAGConfig, retriever):
    llm = Ollama(model=config.llm_model)

    template = """
Use the context to answer.

Context:
{context}

Question:
{question}

Answer:
"""

    prompt = PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt}
    )

    print("\n🤖 RAG ready")

    return qa_chain


# ===============================
#  MAIN
# ===============================

def main():
    config = RAGConfig()

    print("\n========== RAG FULL VISIBILITY MODE ==========\n")

    # STEP 1
    chunks = load_and_chunk_documents(config, "knowledge.txt")

    # STEP 2
    vector_store = create_vector_store(config, chunks)

    # STEP 3
    retriever = create_retriever(config, vector_store)

    # STEP 4
    qa_chain = create_rag_chain(config, retriever)

    print("\n✅ Ready. Type 'exit' to quit.\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            break

        if not input_guardrail(query):
            print("⚠️ Blocked query")
            continue

        docs = retriever.get_relevant_documents(query)

        print(f"\n📄 Retrieved chunks: {len(docs)}")

        for i, doc in enumerate(docs):
            print(f"\n🔎 Retrieved Chunk {i+1}:")
            print(doc.page_content)
            print("-" * 50)

        if config.simulate_latency:
            time.sleep(2)

        response = qa_chain.invoke({"query": query})
        result = output_guardrail(response["result"])

        print(f"\n🤖 {result}\n")


if __name__ == "__main__":
    main()