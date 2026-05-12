from dotenv import load_dotenv
load_dotenv()

from langchain_mistralai import ChatMistralAI

from langchain.tools import tool

from langchain_core.messages import (
    HumanMessage,
    ToolMessage
)

from rich import print


# TOOL
@tool
def get_text_length(text: str) -> int:
    """Returns the number of characters in a given text."""
    
    return len(text)


# TOOL DICTIONARY
tools = {
    "get_text_length": get_text_length
}


# LLM
llm = ChatMistralAI(
    model="mistral-small-latest"
)


# BIND TOOLS
llm_with_tool = llm.bind_tools(
    [get_text_length]
)


# MESSAGE HISTORY
messages = []


# USER INPUT
prompt = input("You : ")


# HUMAN MESSAGE
query = HumanMessage(content=prompt)

messages.append(query)


# FIRST LLM RESPONSE
result = llm_with_tool.invoke(messages)

messages.append(result)


print("\n===== FIRST RESPONSE =====\n")

print(result)


# TOOL CALL EXECUTION
if result.tool_calls:

    tool_call = result.tool_calls[0]

    tool_name = tool_call["name"]

    tool_args = tool_call["args"]


    print("\n===== TOOL CALLED =====\n")

    print(tool_name)

    print(tool_args)


    # EXECUTE TOOL
    tool_result = tools[tool_name].invoke(tool_args)


    print("\n===== TOOL RESULT =====\n")

    print(tool_result)


    # CREATE TOOL MESSAGE
    tool_message = ToolMessage(
        content=str(tool_result),
        tool_call_id=tool_call["id"]
    )

    messages.append(tool_message)


    # FINAL RESPONSE
    final_result = llm_with_tool.invoke(messages)


    print("\n===== FINAL RESPONSE =====\n")

    print(final_result.content)