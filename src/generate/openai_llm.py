import os
from openai import OpenAI
from src.generate.llm_interface import LLMInterface
from src.utils.logging import get_logger
from src.utils.timing import timer

logger = get_logger(__name__)

class OpenAILLM(LLMInterface):
    """
    OpenAI LLM implementation.
    """
    def __init__(self, model_name: str = "gpt-3.5-turbo", api_key: str = None):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            logger.warning("OpenAI API key not found. OpenAILLM will not be functional.")
        self.model_name = model_name
        self.client = OpenAI(api_key=self.api_key) if self.api_key else None

    @timer("openai_generate")
    def generate(self, prompt: str, **kwargs) -> str:
        if not self.client:
            return "Error: OpenAI client not initialized (API key missing)."
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", 0.1),
                max_tokens=kwargs.get("max_tokens", 512)
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            return f"Error during generation: {e}"
