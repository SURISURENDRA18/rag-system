import faiss
import numpy as np
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

#MODELS
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

#STORAGE
index = faiss.IndexFlatL2(768)
documents = []


#RESET
def reset_index():
    global index, documents
    index.reset()
    documents = []
    print("Index reset!")


#ADD DOCUMENTS
def add_documents(chunks):
    global documents

    if not chunks:
        print("No chunks to add!")
        return

    embeddings = embedding_model.embed_documents(chunks)
    vectors = np.array(embeddings).astype("float32")

    index.add(vectors)
    documents.extend(chunks)

    print("Total documents stored:", len(documents))


#SEARCH
def search(query, k=10):
    if not documents:
        print("No documents found!")
        return []

    #FAISS retrieval
    query_vec = embedding_model.embed_query(query)
    query_vec = np.array([query_vec]).astype("float32")

    distances, indices = index.search(query_vec, k)

    candidates = []
    for i in indices[0]:
        if i < len(documents):
            candidates.append(documents[i])

    print("Query:", query)
    print("Distances:", distances)
    print("Initial candidates:", candidates)

    
    if not candidates:
        print("No candidates  fallback to first docs")
        return documents[:3]

    #Reranking
    try:
        pairs = [(query, doc) for doc in candidates]
        scores = reranker.predict(pairs)

        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)

        top_docs = [doc for doc, _ in ranked[:3]]

        print("Reranked results:", top_docs)

        
        if not top_docs:
            print("Empty rerank  fallback")
            return candidates[:3]

        return top_docs

    except Exception as e:
        print("Reranker failed:", e)

        #fallback
        return candidates[:3]
    