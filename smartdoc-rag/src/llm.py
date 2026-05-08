from groq import Groq
from dotenv import load_dotenv
import os

base_dir = os.path.dirname(os.path.dirname(__file__))
env_path = os.path.join(base_dir, ".env")

load_dotenv(env_path)

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)

def generate_answer(context, query):
    prompt = f"""
Answer the question using the context below.

Context:
{context}

Question:
{query}
"""

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "user", "content": prompt}
        ]
    )

    return response.choices[0].message.content