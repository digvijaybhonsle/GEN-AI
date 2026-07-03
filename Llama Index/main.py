import os
from dotenv import load_dotenv

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    Settings
)

from llama_index.llms.mistralai import MistralAI
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Load environment variables
load_dotenv()

# Get API key
MISTRAL_API_KEY = os.getenv("MISTRAL_API_KEY")

if not MISTRAL_API_KEY:
    raise ValueError("MISTRAL_API_KEY not found in .env file")

# Configure Mistral LLM
Settings.llm = MistralAI(
    api_key=MISTRAL_API_KEY,
    model="mistral-small-latest"
)

# Configure local embedding model
Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Load documents from data folder
documents = SimpleDirectoryReader("data").load_data()

print(f"Loaded {len(documents)} documents")

# Create vector index
index = VectorStoreIndex.from_documents(
    documents,
    show_progress=True
)

# Create query engine
query_engine = index.as_query_engine()

# Query
query = "What is this document about?"

response = query_engine.query(query)

print("\nQuery:")
print(query)

print("\nResponse:")
print(response)