from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage
)

load_dotenv()

model = ChatMistralAI(
    model="mistral-small-latest",
    temperature=0.7
)

messages = [
    SystemMessage(
        content="You are a helpful assistant."
    ),
]

print("------- Welcome to MistralAI Chatbot -------")

while True:
    prompt = input("You : ")

    if prompt.lower() == "0":
        print("Exiting the chatbot. Goodbye!")
        break

    messages.append(
        HumanMessage(content=prompt)
    )

    response = model.invoke(messages)

    messages.append(
        AIMessage(content=response.content)
    )

    print(f"MistralAI : {response.content}\n")