from dotenv import load_dotenv
load_dotenv()

from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# SEARCH TOOL
search_tool = TavilySearchResults(max_results=5)


# LLM
llm = ChatMistralAI(
    model="mistral-small-latest",
    temperature=0.7
)


# PROMPT
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a helpful AI assistant.

Summarize the provided news into:
- clear bullet points
- short explanations
- easy-to-understand format
"""
        ),

        (
            "human",
            """
News:
{news}
"""
        )
    ]
)


# OUTPUT PARSER
parser = StrOutputParser()


# CHAIN
chain = prompt | llm | parser


# SEARCH NEWS
news_result = search_tool.run(
    "latest news about AI 2026"
)


# GENERATE SUMMARY
result = chain.invoke(
    {
        "news": news_result
    }
)


print("\n===== AI NEWS SUMMARY =====\n")
print(result)