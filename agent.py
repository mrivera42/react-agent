from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain.agents import create_agent

@tool
def add(a: int, b: int):
    """Add two numbers."""
    return a + b

@tool 
def her_name():
    """Returns her name."""
    return 'sarah'

@tool 
def weather(city: str):
    """get the current weather forcast for given city"""
    return f'The current weather for {city} is 77 F and sunny.'



agent = create_agent(
    "gpt-5",
    tools=[add, her_name, weather]
)

# final = agent.invoke({"messages": [{"role":"user","content":"what is 2 + 2"}]})
# print(final['messages'][-1].content)

for chunk in agent.stream({
    "messages": [{"role": "user", "content": "how's the weather on St. Simons Island, and what is her name, and what's 4 + 5?"}]
}, stream_mode="values"):
    # Each chunk contains the full state at that point
    latest_message = chunk["messages"][-1]
    if latest_message.content:
        print(f"Agent: {latest_message.content}")
    elif latest_message.tool_calls:
        print(f"Calling tools: {[tc['name'] for tc in latest_message.tool_calls]}")

