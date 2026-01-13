import re
import unicodedata

def clean_text(text: str) -> str:
    """
    Standardizes whitespace and removes non-printable characters.
    """
    # Normalize unicode
    text = unicodedata.normalize('NFKC', text)
    # Replace newlines/tabs with space
    text = re.sub(r'[\r\n\t]+', ' ', text)
    # Remove multiple spaces
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def split_sentences(text: str) -> list[str]:
    """
    Simple rule-based sentence splitting.
    """
    # Look for sentence endings that aren't followed by a lowercase letter (to avoid e.g., Mr. Smith)
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in sentences if s.strip()]
