from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(docs: list, chunk_size=500, chunk_overlap=50) -> list:
    """Split documents into overlapping chunks for better retrieval."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = splitter.split_documents(docs)
    print(f"✅ Created {len(chunks)} chunks from {len(docs)} pages")
    return chunks
