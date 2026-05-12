from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

data = TextLoader("document loaders/notes.txt")

docs = data.load()
splitter = CharacterTextSplitter(separator="\n", chunk_size=10, chunk_overlap=1)
splits = splitter.split_documents(docs)
print(splits)
