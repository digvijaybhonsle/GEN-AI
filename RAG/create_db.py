#load pdf
#split into chunks
#create the embeddings
#store the embeddings in chroma db

from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings


load_dotenv()
loader = PyPDFLoader("document loaders/deeplearning.pdf")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = splitter.split_documents(docs)

embedding_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vectorstore = Chroma.from_documents(
    documents = chunks,
    embedding = embedding_model,
    persist_directory="chroma_db",
    collection_name = "deeplearning_collection"
)