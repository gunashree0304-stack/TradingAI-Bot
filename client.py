import os
from openai import OpenAI

# Initialize the same client you used in inference.py
HF_TOKEN = os.getenv("HF_TOKEN")
client = OpenAI(
    base_url="https://router.huggingface.co/v1",
    api_key=HF_TOKEN,
)

def get_action(state):
    """Function the grader calls to get a move from your AI"""
    prompt = f"State: {state}. Action (0=Hold, 1=Buy, 2=Sell)? Reply with 1 digit."
    response = client.chat.completions.create(
        model="meta-llama/Llama-3.2-1B-Instruct",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=2,
        temperature=0.1
    )
    content = response.choices[0].message.content.strip()
    # Extract just the number
    digit = ''.join(filter(str.isdigit, content))
    return int(digit[0]) if digit else 0