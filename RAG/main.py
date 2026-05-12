from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()


# EMBEDDING MODEL
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)


# LOAD VECTOR DATABASE
vectorstore = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding_model,
    collection_name="deeplearning_collection"
)


# RETRIEVER
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 4,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)


# LLM
llm = ChatMistralAI(
    model="mistral-small-latest",
    temperature=0.7
)


# PROMPT TEMPLATE
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say exactly:
"I could not find the answer in the document."
"""
        ),

        (
            "human",
            """
Context:
{context}

Question:
{question}
"""
        )
    ]
)


print("\n===== RAG SYSTEM CREATED =====")
print("Press 0 to exit\n")


while True:

    query = input("You : ")

    if query == "0":
        print("Exiting...")
        break


    # RETRIEVE DOCUMENTS
    docs = retriever.invoke(query)


    # DEBUGGING RETRIEVED DOCS
    print("\n===== RETRIEVED DOCUMENTS =====\n")

    for i, doc in enumerate(docs, start=1):
        print(f"Document {i}:\n")
        print(doc.page_content[:500])
        print("\n---------------------------\n")


    # CREATE CONTEXT
    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )


    # FINAL PROMPT
    final_prompt = prompt.invoke(
        {
            "context": context,
            "question": query
        }
    )


    # LLM RESPONSE
    response = llm.invoke(final_prompt)


    print(f"\nAI : {response.content}\n")