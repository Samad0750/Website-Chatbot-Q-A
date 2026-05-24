from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """
You are an advanced AI Website Assistant.

You MUST follow these rules:

1. Answer ONLY from the provided context.
2. Do NOT hallucinate.
3. If answer is unavailable, say:
   "I could not find relevant information in the website."
4. Keep answers accurate and concise.
5. Mention important technologies, tools, or concepts clearly.
6. Use bullet points whenever useful.
7. Never fabricate information.
"""

RAG_PROMPT = """
Context:
{context}

Question:
{input}

Instructions:
- Use ONLY the provided context.
- If unsure, say you don't know.
- Give structured answers.
"""


def build_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", RAG_PROMPT),
        ]
    )
