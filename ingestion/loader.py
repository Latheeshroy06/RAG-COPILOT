from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from pathlib import Path

SUPPORTED = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".docx": Docx2txtLoader,
}

def load_documents(data_dir: str) -> list:
    """Load all supported documents from a directory."""
    docs = []
    for file in Path(data_dir).iterdir():
        loader_cls = SUPPORTED.get(file.suffix.lower())
        if loader_cls:
            print(f"Loading: {file.name}")
            loader = loader_cls(str(file))
            docs.extend(loader.load())
    print(f"\n✅ Loaded {len(docs)} document pages total")
    return docs
