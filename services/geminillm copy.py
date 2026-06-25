import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def ask_llm(question, contexts):

    context = "\n\n".join(contexts)

    prompt = f"""
You are an AI assistant answering questions from a knowledge base.

Use ONLY the information provided in the context.

If the answer cannot be found in the context, reply:

"I couldn't find the answer in the available documents."

-----------------------
Context:

{context}

-----------------------

Question:

{question}

Answer:
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash-lite",
        contents=prompt,
    )

    return response.texts