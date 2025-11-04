from langgraph.graph import StateGraph,START,END
from src.states.blog_state import State
from src.LLMs.load_llm import GroqLLM
from src.nodes.blog_node import BlogNode

class GraphBuilder:
    def __init__(self,llm):
        self.llm = llm
        self.graph = StateGraph(State)
        
    def build_basic_blog_generation_graph(self):
        """Graph for basic blog generation based on a topic in default language(English)"""
        
        llm = self.llm
        blog_node = BlogNode(llm)
        
        #add nodes
        self.graph.add_node("Title Generation", blog_node.title_creation)
        self.graph.add_node("Content Generation", blog_node.content_generation)
        
        #add edges
        self.graph.add_edge(START, "Title Generation")
        self.graph.add_edge("Title Generation", "Content Generation")
        self.graph.add_edge("Content Generation", END)
        
        return self.graph
    
    def build_blog_with_language_graph(self):
        """Graph for blog generation based on a topic and language"""
        
        llm = self.llm
        blog_node = BlogNode(llm)
        
        #add nodes
        self.graph.add_node("Title Generation", blog_node.title_creation)
        self.graph.add_node("Content Generation", blog_node.content_generation)
        self.graph.add_node("Route", blog_node.route_node)
        self.graph.add_node("Hindi Translation",lambda state: blog_node.translation({**state, "current_language": "Hindi"}))
        self.graph.add_node("Spanish Translation",lambda state: blog_node.translation({**state, "current_language": "Spanish"}))
        self.graph.add_node("French Translation",lambda state: blog_node.translation({**state, "current_language": "French"}))
        self.graph.add_node("Telugu Translation",lambda state: blog_node.translation({**state, "current_language": "Telugu"}))
        #add edges
        self.graph.add_edge(START, "Title Generation")
        self.graph.add_edge("Title Generation", "Content Generation")
        self.graph.add_edge("Content Generation", "Route")
        self.graph.add_conditional_edges("Route", blog_node.route_decision,{
            "Hindi Translation": "Hindi Translation",
            "Spanish Translation": "Spanish Translation",
            "French Translation": "French Translation",
            "Telugu Translation": "Telugu Translation",
            "Content Generation": END # Default route
        })
        self.graph.add_edge("Hindi Translation", END)
        self.graph.add_edge("Spanish Translation", END)
        self.graph.add_edge("French Translation", END)
        self.graph.add_edge("Telugu Translation", END)
        
        return self.graph
    
    def setup_graph(self,usecase: str):
        """Setup the graph based on the usecase"""
        if usecase == "basic_blog_generation":
            self.build_basic_blog_generation_graph()
        elif usecase == "blog_with_language":
            self.build_blog_with_language_graph()
        else:
            raise ValueError(f"Unknown usecase: {usecase}")
        
        return self.graph.compile()



# Create an instance of the graph for easy access
from dotenv import load_dotenv
import os
load_dotenv()
api_key = os.getenv("GROQ_API_KEY")

llm = GroqLLM(api_key=api_key).load_model()
blog_agent = GraphBuilder(llm).build_blog_with_language_graph().compile()