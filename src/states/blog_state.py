from pydantic import BaseModel,Field
from typing_extensions import TypedDict
class BlogState(BaseModel):
    title: str = Field(..., description="The title of the blog post")
    content: str = Field(..., description="The content of the blog post")
    
class State(TypedDict):
    """class representing the state of the blog"""
    topic: str
    blog: BlogState
    current_language: str
