import os
from fastapi import APIRouter, UploadFile, HTTPException
from fastapi.responses import StreamingResponse
from rag.ingestion import load_pdf, load_txt, chunk_text
from rag.retriever import add_documents, search, reset_index, documents
from rag.graph import build_graph
from rag.llm import stream_answer

router = APIRouter()
graph = build_graph()

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


#UPLOAD
@router.post("/upload")
async def upload_file(file: UploadFile):
    try:
        file_path = os.path.join(UPLOAD_DIR, file.filename)

        with open(file_path, "wb") as f:
            f.write(await file.read())

        # Load text
        if file.filename.endswith(".pdf"):
            text = load_pdf(file_path)
        elif file.filename.endswith(".txt"):
            text = load_txt(file_path)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")

        if not text.strip():
            raise HTTPException(status_code=400, detail="Empty or unreadable document")

        # Chunking
        chunks = chunk_text(text)

        
        reset_index()

    
        add_documents(chunks)

        return {"message": "File processed successfully"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


#QUERY
@router.get("/query")
def query(q: str):
    try:
        result = graph.invoke({"question": q})
        return {"answer": result.get("answer", "No answer generated")}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))



@router.get("/stream")
def stream(q: str):
    try:
        docs = search(q)

        
        if not docs:
            print("No relevant docs, using fallback...")
            docs = documents[:3]  

        context = "\n\n---\n\n".join(docs)

        print("STREAM QUERY:", q)
        print("CONTEXT SAMPLE:", context[:300])

        def generator():
            try:
                for token in stream_answer(context, q):
                    yield token
            except Exception as e:
                yield f"\nError: {str(e)}"

        return StreamingResponse(generator(), media_type="text/plain")

    except Exception as e:
        def error_gen():
            yield f"Error: {str(e)}"
        return StreamingResponse(error_gen(), media_type="text/plain")