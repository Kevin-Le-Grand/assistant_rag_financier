
from pathlib import Path
import re
import uuid

import json

from tqdm import tqdm

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

from docling_core.transforms.chunker.tokenizer.huggingface import (
    HuggingFaceTokenizer
)

from transformers import AutoTokenizer

from langchain_core.documents import Document

from langchain_text_splitters import RecursiveCharacterTextSplitter



# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PDF_FOLDER = Path("dic")

EMBEDDING_MODEL = "intfloat/multilingual-e5-base"

MAX_TOKENS = 450

DOCUMENT_TYPE = "DIC"


# --------------------------------------------------
# 2. Initialisation du tokenizer
# --------------------------------------------------

hf_tokenizer = AutoTokenizer.from_pretrained(
    EMBEDDING_MODEL
)

tokenizer = HuggingFaceTokenizer(
    tokenizer=hf_tokenizer,
    max_tokens=MAX_TOKENS
)


# --------------------------------------------------
# 3. Initialisation du chunker et du splitter si le chunck est trop grand
# --------------------------------------------------

chunker = HybridChunker(
    tokenizer=tokenizer,
    merge_peers=True,
    repeat_table_header=True
)

splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
    hf_tokenizer,
    chunk_size=250,
    chunk_overlap=40,
    separators=["\n\n", "\n", r"(?<=[.!?])\s+", " ", ""],
    is_separator_regex=True,
)


# --------------------------------------------------
# 4. Initialisation du parser
# --------------------------------------------------

converter = DocumentConverter()


# --------------------------------------------------
# 5. Extraction de l'ISIN
# --------------------------------------------------

def valid_isin(code):
    digits = "".join(str(int(c, 36)) for c in code)
    total = sum(sum(divmod(int(d) * (1 + i % 2), 10))
                for i, d in enumerate(reversed(digits)))
    return total % 10 == 0

def extract_isin(text):
    for code in re.findall(r"\b[A-Z]{2}[A-Z0-9]{9}[0-9]\b", text):
        if valid_isin(code):
            return code
    return None


# --------------------------------------------------
# 6. Parsing et chunking des PDF
# --------------------------------------------------

chunks = []

pdf_files = list(PDF_FOLDER.glob("*.pdf"))

print(f"{len(pdf_files)} fichiers PDF trouvés.")


for pdf_path in tqdm(pdf_files):

    try:

        # Parsing du PDF
        result = converter.convert(str(pdf_path))

        dl_doc = result.document

        # Export du texte pour récupérer l'ISIN
        full_text = dl_doc.export_to_markdown()

        isin = extract_isin(full_text)
        if isin is None:
            print(f"ISIN introuvable : {pdf_path.name}")

        # Chunking avec Docling
        doc_chunks = chunker.chunk(dl_doc=dl_doc)

        for chunk in doc_chunks:

            headings = chunk.meta.headings or []
            section = " > ".join(headings) or "Non classé"

            # Les tableaux restent tels que Docling les a découpés
            has_table = any(
                item.label == "table" for item in chunk.meta.doc_items
            )

            # On découpe le texte brut, sans les titres
            parts = [chunk.text] if has_table else splitter.split_text(chunk.text)

            for part in parts:

                # Les titres sont rajoutés à chaque morceau
                chunks.append(Document(
                    page_content="\n".join(headings + [part]),
                    metadata={
                        "source": pdf_path.name,
                        "isin": isin,
                        "section": section,
                        "document_type": DOCUMENT_TYPE,
                        "chunk_id": str(uuid.uuid4())
                    }
                ))
            

    except Exception as e:

        print(f"Erreur sur {pdf_path.name} : {e}")


# --------------------------------------------------
# 8. Sauvegarde des chunks
# --------------------------------------------------

OUTPUT_FOLDER = Path("output")

OUTPUT_FOLDER.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_FOLDER / "chunks_docling.jsonl"

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    for chunk in chunks:

        data = {
            "page_content": chunk.page_content,
            "metadata": chunk.metadata
        }

        f.write(
            json.dumps(data, ensure_ascii=False) + "\n"
        )

print(f"{len(chunks)} chunks sauvegardés dans {OUTPUT_FILE}")
