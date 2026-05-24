from langchain_huggingface import HuggingFaceEmbeddings


def create_embedding_model(model_name: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model_name)
