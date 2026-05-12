from dotenv import load_dotenv
import os
import requests
import streamlit as st

load_dotenv()

from langchain_mistralai import ChatMistralAI
from langchain.tools import tool
from tavily import TavilyClient
from langchain.agents import create_agent

# =====================================
# PAGE CONFIG
# =====================================

st.set_page_config(
    page_title="AI City Assistant",
    page_icon="🌍",
    layout="wide"
)

st.title("🌍 AI City Assistant")
st.write("Ask weather, news, and city-related questions using AI Agent")

# =====================================
# API KEYS
# =====================================

OPENWEATHER_API_KEY = os.getenv("OPENWEATHER_API_KEY")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# =====================================
# WEATHER TOOL
# =====================================

@tool
def get_weather(city: str) -> str:
    """Get current weather of a city"""

    url = (
        f"https://api.openweathermap.org/data/2.5/weather"
        f"?q={city}&appid={OPENWEATHER_API_KEY}&units=metric"
    )

    response = requests.get(url)
    data = response.json()

    if str(data.get("cod")) != "200":
        return f"Could not fetch weather for {city}"

    weather = data["weather"][0]["description"]
    temperature = data["main"]["temp"]
    humidity = data["main"]["humidity"]
    wind_speed = data["wind"]["speed"]

    return (
        f"Weather in {city}:\n"
        f"- Description: {weather}\n"
        f"- Temperature: {temperature}°C\n"
        f"- Humidity: {humidity}%\n"
        f"- Wind Speed: {wind_speed} m/s"
    )

# =====================================
# NEWS TOOL
# =====================================

tavily_client = TavilyClient(api_key=TAVILY_API_KEY)

@tool
def get_news(query: str) -> str:
    """Search latest news or information from internet"""

    response = tavily_client.search(
        query=query,
        search_depth="basic",
        max_results=5
    )

    results = response.get("results", [])

    if not results:
        return "No news found"

    final_result = []

    for item in results:
        final_result.append(
            f"""
Title: {item.get('title')}

Content: {item.get('content')}

URL: {item.get('url')}
"""
        )

    return "\n".join(final_result)

# =====================================
# LLM SETUP
# =====================================

llm = ChatMistralAI(
    model="open-mistral-7b",
    temperature=0.7,
    max_retries=3,
    timeout=60
)

# =====================================
# CREATE AGENT
# =====================================

agent = create_agent(
    model=llm,
    tools=[get_weather, get_news],
    system_prompt="""
You are a smart AI city assistant.

You can:
- Provide weather information
- Search latest news
- Answer city related queries
- Use tools whenever needed

Always provide clear and useful answers.
"""
)

# =====================================
# SIDEBAR
# =====================================

with st.sidebar:

    st.header("⚙️ App Information")

    st.write("### Tools Enabled")
    st.write("✅ Weather Tool")
    st.write("✅ News Search Tool")
    st.write("✅ AI Agent")
    st.write("✅ Groq LLM")

    st.divider()

    st.write("### Model")
    st.code("llama3-8b-8192")

    st.divider()

    st.write("### Example Queries")

    st.info("What's the weather in Nagpur?")
    st.info("Latest AI news")
    st.info("News about Mumbai")
    st.info("Weather in Delhi")

# =====================================
# SESSION STATE
# =====================================

if "messages" not in st.session_state:
    st.session_state.messages = []

# =====================================
# DISPLAY CHAT HISTORY
# =====================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# =====================================
# USER INPUT
# =====================================

user_input = st.chat_input("Ask something...")

if user_input:

    # Save User Message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_input
        }
    )

    # Show User Message
    with st.chat_message("user"):
        st.markdown(user_input)

    # AI RESPONSE
    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            try:

                result = agent.invoke(
                    {
                        "messages": [
                            {
                                "role": "user",
                                "content": user_input
                            }
                        ]
                    }
                )

                response = result["messages"][-1].content

                st.markdown(response)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": response
                    }
                )

            except Exception as e:

                error_message = f"Error: {str(e)}"

                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message
                    }
                )

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption("Built with Streamlit + LangChain + MistralAI + Tavily + OpenWeather")