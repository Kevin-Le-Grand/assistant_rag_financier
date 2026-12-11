
from pathlib import Path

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
# 5. Affichage des résultats
# --------------------------------------------------

print(f"\nNombre total de chunks : {len(chunks)}")

for i, chunk in enumerate(chunks[:5]):

    print(f"\n--- CHUNK {i + 1} ---")

    print("Source :", chunk.metadata.get("source"))
    print("Page :", chunk.metadata.get("page"))
    print("Contenu :", chunk.page_content[:300])
