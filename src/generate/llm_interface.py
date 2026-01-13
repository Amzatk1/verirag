from abc import ABC, abstractmethod

class LLMInterface(ABC):
    """
    Abstract base class for LLM interfaces.
    """
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """
        Generates text from a prompt.
        """
        pass
