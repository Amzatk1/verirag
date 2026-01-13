from dataclasses import dataclass
from pathlib import Path
from typing import List
import pypdf
from src.utils.logging import get_logger

logger = get_logger(__name__)

@dataclass
class Document:
    doc_id: str
    source: str
    text: str

class DocumentLoader:
    """
    Loads documents from various formats (txt, pdf).
    """
    def __init__(self, raw_dir: str):
        self.raw_dir = Path(raw_dir)

    def load_all(self) -> List[Document]:
        documents = []
        if not self.raw_dir.exists():
            logger.warning(f"Raw directory {self.raw_dir} does not exist.")
            return documents

        for file_path in self.raw_dir.glob("*"):
            if file_path.suffix.lower() == ".txt":
                doc = self._load_txt(file_path)
            elif file_path.suffix.lower() == ".pdf":
                doc = self._load_pdf(file_path)
            else:
                logger.info(f"Skipping unsupported file type: {file_path.name}")
                continue
            
            if doc:
                documents.append(doc)
        
        logger.info(f"Loaded {len(documents)} documents.")
        return documents

    def _load_txt(self, path: Path) -> Document:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                text = f.read()
            return Document(doc_id=path.stem, source=str(path), text=text)
        except Exception as e:
            logger.error(f"Error loading TXT {path}: {e}")
            return None

    def _load_pdf(self, path: Path) -> Document:
        try:
            text = ""
            with open(path, 'rb') as f:
                reader = pypdf.PdfReader(f)
                for page in reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return Document(doc_id=path.stem, source=str(path), text=text)
        except Exception as e:
            logger.error(f"Error loading PDF {path}: {e}")
            return None
