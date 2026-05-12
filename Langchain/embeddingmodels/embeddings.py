from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

texts = [
    "You are going to learn GenAI",
    "LangChain helps build LLM applications",
    "Embeddings convert text into vectors",
    "Vector databases are used in RAG systems"
]

vectors = embeddings.embed_documents(texts)

print(vectors)
print(f"Total vectors: {len(vectors)}")
print(f"Vector dimension: {len(vectors[0])}")