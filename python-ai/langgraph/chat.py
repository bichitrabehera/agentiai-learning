from dotenv import load_dotenv
from langgraph.graph.message import add_messages
from langgraph.graph.state import StateGraph, START , END
from typing_extensions import TypedDict
from typing import Annotated
from langchain.chat_models import init_chat_model
load_dotenv()

llm = init_chat_model(
  "gpt-4.1-mini",
  temperature=0,
  model_provider="openai"
)

class State(TypedDict):
  messages : Annotated[list, add_messages]

def chatbot(state:State):
  response = llm.invoke(state.get("messages"))
  return response

def samplenode(state:State):
  return { "messages" : ["Sample message appended"] }

graph_builder = StateGraph(State)

graph_builder.add_node("chatbot",chatbot)
graph_builder.add_node("samplenode",samplenode)


graph_builder.add_edge(START,"chatbot")
graph_builder.add_edge("chatbot","samplenode")
graph_builder.add_edge("samplenode",END)

graph = graph_builder.compile()

updated_state = graph.invoke(State({"messages":["Hi , i am bichitra behera"]}))
print(updated_state)
