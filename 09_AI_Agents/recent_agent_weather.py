
import os
import json
import requests

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun

from langchain_core.prompts import PromptTemplate
from langchain_classic.agents import create_react_agent, AgentExecutor


# STEP 1: Load environment variables
load_dotenv()

# STEP 2: Initialize the LLM
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

# STEP 3: Create DuckDuckGo search tool
search_tool = DuckDuckGoSearchRun()


# STEP 4: Create weather tool
@tool
def get_weather_data(city: str) -> str:
    """
    Fetch current weather information for a given city.
    """

    # Get latitude and longitude of the city
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"

    geo_response = requests.get(
        geo_url,
        params={
            "name": city,
            "count": 1
        },
        timeout=15
    )

    geo_response.raise_for_status()
    geo_data = geo_response.json()

    if not geo_data.get("results"):
        return f"City {city} not found."

    location = geo_data["results"][0]

    latitude = location["latitude"]
    longitude = location["longitude"]

    # Fetch current weather
    weather_url = "https://api.open-meteo.com/v1/forecast"

    weather_response = requests.get(
        weather_url,
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,"
                "relative_humidity_2m,"
                "apparent_temperature,"
                "weather_code,"
                "wind_speed_10m"
            ),
            "timezone": "auto"
        },
        timeout=15
    )

    weather_response.raise_for_status()
    weather_data = weather_response.json()

    return json.dumps({
        "city": city,
        "temperature": weather_data["current"]["temperature_2m"],
        "humidity": weather_data["current"]["relative_humidity_2m"],
        "feels_like": weather_data["current"]["apparent_temperature"],
        "weather_code": weather_data["current"]["weather_code"],
        "wind_speed": weather_data["current"]["wind_speed_10m"]
    })


# STEP 5: Collect tools
tools = [
    search_tool,
    get_weather_data
]

# STEP 6: Create ReAct prompt manually

template = """
Answer the following questions as best you can.

You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: think about what to do
Action: the action to take, must be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat)
Thought: I now know the final answer
Final Answer: the final answer to the original question

Begin!

Question: {input}
Thought:{agent_scratchpad}
"""

prompt = PromptTemplate.from_template(template)


# STEP 7: Create ReAct agent
agent = create_react_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)


# STEP 8: Create AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)


# STEP 9: Ask a question
response = agent_executor.invoke({
    "input": (
        "Find the capital of Madhya Pradesh, "
        "then find its current weather condition."
    )
})


# STEP 10: Print final answer
print("\nFINAL ANSWER:")
print(response["output"])
