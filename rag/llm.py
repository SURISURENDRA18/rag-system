import os
from groq import Groq

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def build_prompt(context, question):
    return f"""
You are a precise RAG assistant.

Use ONLY the context below.

If the context is unclear or mixed, say:
"The retrieved context is not clear enough to answer."

Context:
{context}

Question:
{question}
"""


def generate_answer(context, question):
    prompt = build_prompt(context, question)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    return response.choices[0].message.content



def stream_answer(context, question):
    prompt = build_prompt(context, question)

    stream = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        stream=True,
        temperature=0.2
    )

    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content