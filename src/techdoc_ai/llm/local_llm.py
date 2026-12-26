
from langchain_ollama import ChatOllama


def get_llm() -> ChatOllama:
    """Create and return the local Qwen language model."""

    return ChatOllama(
        model="qwen2.5:1.5b",
        temperature=0,
        num_ctx=4096,
        num_predict=512,
        keep_alive="10m",
    )
