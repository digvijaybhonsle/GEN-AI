from dotenv import load_dotenv
import os
import requests

load_dotenv()

from tavily import TavilyClient

from rich import print

from langchain.tools import tool
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import ToolMessage
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call

# ======================================================
# API KEYS
# ======================================================

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

# ======================================================
# WEATHER TOOL
# ======================================================

@tool
def get_weather(city: str) -> str:
    """
    Get current weather information for a city.
    """

    try:

        url = (
            f"http://api.openweathermap.org/data/2.5/weather"
            f"?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"
        )

        response = requests.get(url, timeout=10)

        data = response.json()

        if str(data.get("cod")) != "200":
            return f"❌ Could not fetch weather for {city}"

        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        weather = data["weather"][0]["description"]
        wind_speed = data["wind"]["speed"]

        return (
            f"🌦️ Weather Report for {city}\n\n"
            f"🌡️ Temperature: {temp}°C\n"
            f"🤒 Feels Like: {feels_like}°C\n"
            f"💧 Humidity: {humidity}%\n"
            f"🌬️ Wind Speed: {wind_speed} m/s\n"
            f"☁️ Condition: {weather}"
        )

    except Exception as e:
        return f"Weather Tool Error: {str(e)}"


# ======================================================
# NEWS TOOL
# ======================================================

tavily_client = TavilyClient(api_key=TAVILY_API_KEY)


@tool
def get_news(topic: str) -> str:
    """
    Search latest news from the internet.
    Useful for AI, technology, politics,
    sports, cities, companies, etc.
    """

    try:

        response = tavily_client.search(
            query=f"latest news about {topic}",
            search_depth="advanced",
            max_results=5
        )

        results = response.get("results", [])

        if not results:
            return f"❌ No news found for {topic}"

        news_items = []

        for idx, item in enumerate(results, start=1):

            title = item.get("title", "No title")
            content = item.get("content", "No content")
            url = item.get("url", "")

            news_items.append(
                f"""
📰 News {idx}

Title:
{title}

Summary:
{content}

Source:
{url}
"""
            )

        return "\n".join(news_items)

    except Exception as e:
        return f"News Tool Error: {str(e)}"


# ======================================================
# LLM
# ======================================================

llm = ChatMistralAI(
    model="open-mistral-7b",
    temperature=0.7,
    max_retries=3,
    timeout=60
)

# ======================================================
# HUMAN APPROVAL MIDDLEWARE
# ======================================================

@wrap_tool_call
def human_approval(request, handler):
    """
    Ask user approval before executing tools.
    """

    tool_name = request.tool_call["name"]

    print(f"\n🔧 Agent wants to call tool: [cyan]{tool_name}[/cyan]")

    confirm = input("Approve tool call? (yes/no): ")

    if confirm.lower() != "yes":

        return ToolMessage(
            content="❌ Tool call denied by user.",
            tool_call_id=request.tool_call["id"]
        )

    return handler(request)


# ======================================================
# CREATE AGENT
# ======================================================

agent = create_agent(
    model=llm,
    tools=[get_weather, get_news],
    system_prompt="""
You are a smart and helpful AI city assistant.

Your responsibilities:
- Provide weather information
- Search latest news
- Help users with current events
- Be conversational and concise

Always use tools whenever real-time information is needed.
""",
    middleware=[human_approval]
)

# ======================================================
# CHAT LOOP
# ======================================================

print("\n====================================")
print("🌍 CITY INTELLIGENCE AGENT")
print("====================================")
print("Type 'exit' to quit\n")

chat_history = []

while True:

    try:

        user_input = input("🧑 You : ")

        if user_input.lower() == "exit":

            print("\n👋 Exiting chatbot...")
            break

        chat_history.append(
            {
                "role": "user",
                "content": user_input
            }
        )

        result = agent.invoke(
            {
                "messages": chat_history
            }
        )

        final_response = result["messages"][-1].content

        print(f"\n🤖 Bot : {final_response}\n")

        chat_history.append(
            {
                "role": "assistant",
                "content": final_response
            }
        )

        # Prevent huge context
        chat_history = chat_history[-10:]

    except Exception as e:

        print("\n❌ ERROR OCCURRED")
        print(e)
        print()