from langgraph.graph import StateGraph
from typing import TypedDict
from rag.retriever import search
from rag.llm import generate_answer

class RAGState(TypedDict):
    question: str
    context: str
    answer: str

def retrieve(state: RAGState):
    docs = search(state["question"])
    return {"context": "\n".join(docs)}

def generate(state: RAGState):
    answer = generate_answer(state["context"], state["question"])
    return {"answer": answer}

def build_graph():
    builder = StateGraph(RAGState)

    builder.add_node("retrieve", retrieve)
    builder.add_node("generate", generate)

    builder.set_entry_point("retrieve")
    builder.add_edge("retrieve", "generate")

    return builder.compile()