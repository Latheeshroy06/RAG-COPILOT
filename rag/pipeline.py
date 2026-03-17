from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from vectorstore.store import load_vectorstore
from dotenv import load_dotenv
import os

load_dotenv()

def get_llm():
    """Initialize Groq LLM."""
    return ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model_name="llama-3.1-8b-instant",
        temperature=0.2
    )

def get_answer(query: str) -> dict:
    """Retrieve relevant chunks and generate answer using Groq LLM."""
    
 
    db = load_vectorstore()
    results = db.similarity_search(query, k=3)
    
   
    context = ""
    sources = []
    for i, doc in enumerate(results, 1):
        context += f"\n[Source {i}]: {doc.page_content}\n"
        source = doc.metadata.get('source', 'unknown')
        if source not in sources:
            sources.append(source)

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a helpful AI assistant. Use the following context to answer the question.
Always cite the sources at the end of your answer.

Context:
{context}

Question: {question}

Answer: Provide a clear and detailed answer based on the context above.
Citations: List the sources you used.
"""
    )

    llm = get_llm()
    chain = prompt | llm
    response = chain.invoke({
        "context": context,
        "question": query
    })
    
    return {
        "answer": response.content,
        "sources": sources,
        "chunks": [doc.page_content[:200] for doc in results]
    }
