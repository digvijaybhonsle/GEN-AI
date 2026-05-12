from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

from langchain_core.documents import Document

docs = [
    Document(page_content="This is a test document.", metadata={"source": "test_doc.txt"}),
    Document(page_content="Another test document with different content.", metadata={"source": "test_doc2.txt"}),
    Document(page_content="This document is about Python programming.", metadata={"source": "python_doc.txt"})
]

embedding_model = MistralAIEmbeddings(model="mistral-embed")

vectorstore = Chroma.from_documents(
    documents = docs,
    embedding = embedding_model,
    persist_directory="chroma_db",
    collection_name = "test_collection"
)

result = vectorstore.similarity_search("What is this document about?", k=2)

for r in result:
    print(f"Content: {r.page_content}, Source: {r.metadata['source']}")

retriever = vectorstore.as_retriever()

docs = retriever.invoke("What is this document about?")

for d in docs:
    print(f"Content: {d.page_content}, Source: {d.metadata['source']}")