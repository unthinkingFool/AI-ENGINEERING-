import os
import requests
from datetime import date
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_tavily import TavilySearch
from langchain.agents import create_agent

load_dotenv()
os.environ["LANGCHAIN_PROJECT"] = "react agent"
tavily_api_key = os.getenv("TAVILY_API_KEY")

search_tool = TavilySearch(max_results=5)

@tool
def get_weather_data(city: str) -> str:
    """Get the current weather for a city. Input: the city name only, e.g. 'Dhaka'."""
    url = "http://api.weatherstack.com/current"  # free plan supports http only
    params = {"access_key": os.getenv("WEATHER_API_KEY"), "query": city}
    data = requests.get(url, params=params, timeout=15).json()

    if "current" not in data:
        return f"Weather lookup failed: {data.get('error', data)}"

    c = data["current"]
    return (
        f"{data['location']['name']}, {data['location']['country']}: "
        f"{c['temperature']}°C, {', '.join(c['weather_descriptions'])}, "
        f"feels like {c['feelslike']}°C, humidity {c['humidity']}%, "
        f"wind {c['wind_speed']} km/h"
    )

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="openai/gpt-oss-20b",
    temperature=0.2,
)

system_prompt = f"""You are a research assistant. Today's date is {date.today():%B %d, %Y}.

You have exactly two tools:
1. tavilysearch : for facts, news, sports results, or anything that may have changed recently.
2. get_weather_data: current weather for one city. Pass only the city name (e.g. "Dhaka").

How to work:
- First, split the user's message into separate questions.
- Answer each question using a tool. Never answer from memory.
- If a message needs both tools, call both.
- For "latest", "last" or "most recent" questions, put the current year in the search query
  (e.g. "French Open 2026 men's singles champion"). If the results are unclear or outdated,
  search again with different wording before answering.
- If a tool fails or returns nothing useful, say so. Do not guess.
- If a question cannot be answered with these two tools, reply: "I don't have the needed tools for that."

Final answer format: one short line per question, naming where the answer came from.
"""

agent = create_agent(
    model=llm,
    tools=[search_tool, get_weather_data],
    system_prompt=system_prompt,
)

"""
1. Who won the last French Open men's singles, and what is the weather in Dhaka, Bangladesh?
2. what is the imdb rating of the first movie of harry potter
3. where is the headquarter of APPLE inc and what is the temperature there
"""

response = agent.invoke({
    "messages": [{
        "role": "user",
        "content": "where is the headquarter of APPLE inc and what is the temperature there",
    }]
})

print(response["messages"][-1].content)