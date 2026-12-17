import json

chunks = []

with open("chunks_docling.jsonl", "r", encoding="utf-8") as f:

    for line in f:
        chunks.append(json.loads(line))

longest_chunk = max(
    chunks,
    key=lambda chunk: len(chunk["page_content"])
)

print("Longueur :", len(longest_chunk["page_content"]), "caractères")
print("Source :", longest_chunk["metadata"]["source"])
print("Section :", longest_chunk["metadata"]["section"])
print("\nContenu :\n", longest_chunk["page_content"])