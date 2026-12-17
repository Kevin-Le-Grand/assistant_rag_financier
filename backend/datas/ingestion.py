
from pathlib import Path
import json

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

PDF_FOLDER = Path("dic")

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


# --------------------------------------------------
# 2. Récupération des fichiers PDF
# --------------------------------------------------

pdf_files = list(PDF_FOLDER.glob("*.pdf"))

print(f"{len(pdf_files)} fichiers PDF trouvés.")


# --------------------------------------------------
# 3. Extraction du texte avec PyMuPDF
# --------------------------------------------------

documents = []

for pdf_path in pdf_files:

    print(f"Extraction : {pdf_path.name}")

    loader = PyMuPDFLoader(str(pdf_path))

    pages = loader.load()

    documents.extend(pages)


print(f"{len(documents)} pages extraites.")


# --------------------------------------------------
# 4. Découpage en chunks avec LangChain
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ".", " ", ""]
)

chunks = text_splitter.split_documents(documents)


# --------------------------------------------------
# 8. Sauvegarde des chunks
# --------------------------------------------------

OUTPUT_FOLDER = Path("output")

OUTPUT_FOLDER.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_FOLDER / "chunks_recursive.jsonl"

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
