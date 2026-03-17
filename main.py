from ingestion.loader import load_documents
from ingestion.chunker import chunk_documents
from vectorstore.store import build_vectorstore, load_vectorstore
from rag.pipeline import get_answer

DATA_DIR = "./Data"

def ingest():
    """Run the full ingestion pipeline."""
    docs = load_documents(DATA_DIR)
    chunks = chunk_documents(docs)
    db = build_vectorstore(chunks)
    return db

def ask(query: str):
    """Ask a question and get an answer with citations."""
    print(f"\n🔍 Question: {query}")
    print("-" * 50)
    result = get_answer(query)
    print(f"\n🤖 Answer:\n{result['answer']}")
    print(f"\n📚 Sources:")
    for source in result['sources']:
        print(f"  - {source}")

if __name__ == "__main__":
    
    ingest()
    
    
    ask("What is data science?")
    ask("What resources are available for learning data science?")