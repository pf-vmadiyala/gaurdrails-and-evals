import os
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from src.tools import tools

llm = ChatGroq(
    model=os.environ.get("GROQ_MODEL"),
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=0,
)

def build_agent(middleware=None):
    """
    Creates and returns a LangChain agent.
    You can optionally pass a list of middlewares (gaurdrails).
    """
    agent = create_agent(
        model=llm,
        tools=tools,
        middleware=middleware or []
    )
    return agent
    