from sentence_transformers import SentenceTransformer
from langchain_community.llms import Ollama
import faiss
import numpy as np

# ==========================================
# STEP 1: LOAD EMBEDDING MODEL
# ==========================================

print("Loading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# ==========================================
# STEP 2: DOCUMENTS
# ==========================================

documents = [
    "Terraform is an Infrastructure as Code tool.",
    "Docker is used for containerization.",
    "Kubernetes manages container orchestration.",
    "Azure is a cloud computing platform.",
    "GitHub Actions is used for CI/CD automation.",
    "Helm is a package manager for Kubernetes.",
    "Linux is an open-source operating system.",
    "Ansible is used for configuration management.",
    "Prometheus is used for monitoring and alerting.",
    "Jenkins is a CI/CD automation server."
]

# ==========================================
# STEP 3: CREATE DOCUMENT EMBEDDINGS
# ==========================================

print("Creating embeddings...")

document_embeddings = embedding_model.encode(
    documents
)

document_embeddings = np.array(
    document_embeddings
).astype("float32")

# ==========================================
# STEP 4: CREATE FAISS INDEX
# ==========================================

embedding_dimension = document_embeddings.shape[1]

index = faiss.IndexFlatL2(
    embedding_dimension
)

# ==========================================
# STEP 5: STORE EMBEDDINGS
# ==========================================

index.add(document_embeddings)

print(
    f"Stored {index.ntotal} documents in FAISS"
)

# ==========================================
# STEP 6: LOAD LOCAL LLM
# ==========================================

llm = Ollama(
    model="mistral"
)

# ==========================================
# STEP 7: CHAT LOOP
# ==========================================

print("\nRAG Assistant Started")
print("Type 'exit' to quit\n")

while True:

    question = input("Question: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    # ======================================
    # STEP 8: EMBED USER QUESTION
    # ======================================

    question_embedding = embedding_model.encode(
        [question]
    )

    question_embedding = np.array(
        question_embedding
    ).astype("float32")

    # ======================================
    # STEP 9: SEARCH VECTOR DATABASE
    # ======================================

    k = 3

    distances, indices = index.search(
        question_embedding,
        k
    )

    # ======================================
    # STEP 10: RETRIEVE DOCUMENTS
    # ======================================

    retrieved_docs = []

    for idx in indices[0]:
        retrieved_docs.append(
            documents[idx]
        )

    context = "\n".join(
        retrieved_docs
    )

    print("\nRetrieved Context:")
    print(context)

    # ======================================
    # STEP 11: BUILD RAG PROMPT
    # ======================================

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the context below.

Context:
{context}

Question:
{question}

Answer:
"""

    # ======================================
    # STEP 12: SEND TO LLM
    # ======================================

    response = llm.invoke(prompt)

    # ======================================
    # STEP 13: DISPLAY ANSWER
    # ======================================

    print("\nAI Answer:")
    print(response)
    print("\n" + "=" * 60 + "\n")