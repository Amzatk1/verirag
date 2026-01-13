from typing import Any, Dict, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

from src.utils.logging import get_logger

logger = get_logger(__name__)


class LocalLLM:
    """
    Local HF causal LM wrapper with safe token-length handling.
    """

    def __init__(self, model_name: str, device: Optional[str] = None):
        logger.info(f"Loading local LLM: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)

        if device is None:
            device = "cpu"
        self.device = device

        self.model.to(self.device)
        self.model.eval()

        # HF config often stores context window here; fallback to 2048 for gpt-neo
        self.max_ctx = getattr(self.model.config, "max_position_embeddings", 2048)
        if not self.max_ctx:
            self.max_ctx = 2048

    def _truncate_to_ctx(self, prompt: str, max_new_tokens: int) -> str:
        """
        Ensure prompt tokens + max_new_tokens <= model context window.
        Truncates from the LEFT (keeps the end of prompt, usually most relevant instructions + query).
        """
        max_input_tokens = max(1, self.max_ctx - max_new_tokens)

        enc = self.tokenizer(prompt, return_tensors="pt", truncation=False)
        input_ids = enc["input_ids"][0]

        if input_ids.shape[0] <= max_input_tokens:
            return prompt

        # Keep last max_input_tokens
        truncated_ids = input_ids[-max_input_tokens:]
        truncated_prompt = self.tokenizer.decode(truncated_ids, skip_special_tokens=True)

        logger.warning(
            f"Prompt truncated: {input_ids.shape[0]} -> {max_input_tokens} tokens "
            f"(ctx={self.max_ctx}, max_new_tokens={max_new_tokens})"
        )
        return truncated_prompt

    def generate(self, prompt: str, **kwargs) -> str:
        """
        kwargs can include: max_new_tokens, do_sample, temperature, top_p, etc.
        """
        max_new_tokens = int(kwargs.get("max_new_tokens", 256))
        do_sample = bool(kwargs.get("do_sample", False))
        temperature = float(kwargs.get("temperature", 0.7))
        top_p = float(kwargs.get("top_p", 0.9))

        safe_prompt = self._truncate_to_ctx(prompt, max_new_tokens=max_new_tokens)

        try:
            inputs = self.tokenizer(safe_prompt, return_tensors="pt").to(self.device)

            with torch.no_grad():
                out = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=do_sample,
                    temperature=temperature if do_sample else None,
                    top_p=top_p if do_sample else None,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            text = self.tokenizer.decode(out[0], skip_special_tokens=True)

            # Return only the generated continuation if possible
            if text.startswith(safe_prompt):
                return text[len(safe_prompt):].strip()
            return text.strip()

        except Exception as e:
            logger.error(f"Local LLM generation error: {e}")
            # Safe fallback (prevents pipeline from returning raw crash text)
            return "Insufficient evidence in the retrieved documents."