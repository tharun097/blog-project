from fastapi import FastAPI,Request
from src.LLMs.load_llm import GroqLLM
from src.graphs.graph_builder import GraphBuilder
from dotenv import load_dotenv
import os,uvicorn

app = FastAPI()

load_dotenv()  # Load environment variables from .env file
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
llm_loader = GroqLLM(api_key=GROQ_API_KEY)
llm = llm_loader.load_model()

graph_builder = GraphBuilder(llm)

@app.post("/generate_blog/")
async def generate_blog(request: Request):
    data = await request.json()
    topic = data.get("topic")
    language = data.get("language")
    
    if not topic:
        return {"error": "Topic is required"}
    
    if topic and language:
        graph = graph_builder.setup_graph(usecase="blog_with_language")
        initial_state = {"topic": topic, "current_language": language}
        result = graph.invoke(initial_state)
    
    elif topic and not language:
        graph = graph_builder.setup_graph(usecase="basic_blog_generation")
        initial_state = {"topic": topic}
        result = graph.invoke(initial_state)
    
    return result

if __name__ == "__main__":
    uvicorn.run("app:app",host="0.0.0.0",port=8000,reload=True)