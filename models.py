import os
from openai import OpenAI

class TradingAgent:
    def __init__(self):
        # Configuration for the LLM
        self.hf_token = os.getenv("HF_TOKEN")
        self.client = OpenAI(
            base_url="https://router.huggingface.co/v1",
            api_key=self.hf_token,
        )
        self.model_name = "meta-llama/Llama-3.2-1B-Instruct"

    def act(self, state):
        """
        Receives the environment state and returns an action:
        0 = Hold, 1 = Buy, 2 = Sell
        """
        prompt = f"State: {state}. Action (0=Hold, 1=Buy, 2=Sell)? Reply with 1 digit only."
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2,
                temperature=0.1
            )
            content = response.choices[0].message.content.strip()
            # Extract the first digit found in the response
            digit = ''.join(filter(str.isdigit, content))
            return int(digit[0]) if digit else 0
        except Exception as e:
            print(f"Error in model prediction: {e}")
            return 0  # Default to 'Hold' if something goes wrong