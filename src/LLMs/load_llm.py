from langchain_groq import ChatGroq

class GroqLLM:
    def __init__(self,api_key: str):
        self.api_key = api_key
        
    def load_model(self):
        """load the Groq model"""
        self.model = ChatGroq(api_key=self.api_key, model_name="llama-3.1-8b-instant")
        return self.model