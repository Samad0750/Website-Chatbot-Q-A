from langchain_google_genai import ChatGoogleGenerativeAI


def create_llm(model_name: str, temperature: float = 0.2, streaming: bool = True):
    return ChatGoogleGenerativeAI(model=model_name, temperature=temperature, streaming=streaming)
