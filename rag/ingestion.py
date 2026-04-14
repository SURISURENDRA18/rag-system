import fitz  
from langchain_text_splitters import RecursiveCharacterTextSplitter


#CLEAN TEXT
def clean_text(text):
    lines = text.split("\n")
    cleaned = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        
        if len(line) < 3:
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


#PDF LOADER 
def load_pdf(file_path):
    text = ""

    doc = fitz.open(file_path)

    for page in doc:
        text += page.get_text("text") + "\n"

    text = text.strip()

    if not text:
        return ""

    text = clean_text(text)

    return text


#TXT LOADER
def load_txt(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


#CHUNKING
def chunk_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = splitter.split_text(text)

    clean_chunks = []
    seen = set()

    for chunk in chunks:
        chunk = chunk.strip()

        if len(chunk) < 100:
            continue

        # remove duplicates
        if chunk in seen:
            continue

        seen.add(chunk)
        clean_chunks.append(chunk)

    # limit chunks
    clean_chunks = clean_chunks[:500]

    print("Final clean chunks:", len(clean_chunks))
    if clean_chunks:
        print("Sample:", clean_chunks[0][:200])

    return clean_chunks