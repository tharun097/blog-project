from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from src.states.blog_state import State,BlogState
class BlogNode:
    """represents a node in the blog generation graph"""
    def __init__(self,llm):
        self.llm = llm
        
    def title_creation(self, state: State):
        """Generate a catchy title for the blog post based on the given topic."""
        if "topic" in state and state["topic"]:
            prompt = """
                    You are an expert blog content writer. Use Markdown formatting. Generate
                    a single blog title for the {topic}. This title should be creative,concise and SEO friendly.
                    """
            formatted_prompt = prompt.format(topic=state['topic'])
            response = self.llm.invoke(formatted_prompt)
            return {"blog": {"title":response.content}}
    
    def content_generation(self, state: State):
        """Generate the content of the blog post based on the topic."""
        if "topic" in state and state["topic"]:
            prompt = """
                    you are a professional blog post content writer. Generate a detailed and informative blog post based on the following topic: {topic}. 
                    The content should be well-structured, engaging, and provide valuable information to the readers.
                    """
            formatted_prompt = prompt.format(topic=state['topic'])
            response = self.llm.invoke(formatted_prompt)
            return {"blog": {"title":state["blog"]["title"],"content":response.content}}
        
    def route_node(self, state: State):
        """Route the flow based on the selected language"""
        return {"current_language": state["current_language"]}
        
    def translation(self, state: State):
        """Translate the blog content to the specified language."""
        translation_prompt = """
        Translate the following content into {current_language}.
        - Maintain the original tone, style, and formatting.
        - Adapt cultural references and idioms to be appropriate for {current_language}.
        -Note:If telugu language means,concise the content till your potential as well as Avoid repetition. Do not add markdown formatting like **bold** or \n escape sequences.

        ORIGINAL CONTENT:
        {blog_content}
        """
        blog_content = state["blog"]["content"]
        formatted_prompt = translation_prompt.format(current_language=state["current_language"], blog_content=blog_content)
        response = self.llm.with_structured_output(BlogState).invoke(formatted_prompt)
        return {"blog": {"content": response}}
    
    def route_decision(self,state: State):
        """Decision function to route based on the selected language."""
        if state["current_language"] == "hindi":
            return "Hindi Translation"  
        elif state["current_language"] == "spanish":
            return "Spanish Translation"
        elif state["current_language"] == "french":
            return "French Translation"
        elif state["current_language"] == "telugu":
            return "Telugu Translation"
        else:
            return "Content Generation"  # Default route if language not recognized
        
        