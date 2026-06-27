from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from langchain_community.llms import Ollama

import faiss
import numpy as np

# ==========================================================
# STEP 1 - KNOWLEDGE BASE (DOCUMENT)
# ==========================================================

document = """
Terraform is an Infrastructure as Code tool.

Terraform allows cloud infrastructure provisioning.

Terraform State stores infrastructure metadata.

Terraform Modules improve code reusability.

Terraform Backend stores state remotely.

Docker is used for containerization.

Kubernetes manages container orchestration.

Helm is a package manager for Kubernetes.

Azure is a cloud computing platform.

Azure App Service hosts web applications.

Azure Functions provide serverless computing.

AKS stands for Azure Kubernetes Service.

GitHub Actions automates CI/CD workflows.

Prometheus provides monitoring and alerting.

Linux is an open-source operating system.

Ansible is used for configuration management.
"""

# ==========================================================
# STEP 2 - CHUNKING
# ==========================================================

print("\nSplitting document into chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=150,
    chunk_overlap=30
)

chunks = splitter.split_text(document)

print(f"\nTotal Chunks Created: {len(chunks)}")

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}")
    print("-" * 40)
    print(chunk)

# ==========================================================
# STEP 3 - LOAD EMBEDDING MODEL
# ==========================================================

print("\nLoading embedding model...")

embedding_model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)

# ==========================================================
# STEP 4 - CREATE EMBEDDINGS
# ==========================================================

print("\nGenerating embeddings...")

embeddings = embedding_model.encode(chunks)

embeddings = np.array(
    embeddings
).astype("float32")

print(f"\nEmbedding Shape: {embeddings.shape}")

# ==========================================================
# STEP 5 - CREATE VECTOR DATABASE
# ==========================================================

dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# ==========================================================
# STEP 6 - STORE EMBEDDINGS
# ==========================================================

index.add(embeddings)

print(f"\nFAISS Index Created")
print(f"Total vectors stored: {index.ntotal}")

# ==========================================================
# STEP 7 - LOAD LOCAL LLM
# ==========================================================

print("\nLoading Mistral Model...")

llm = Ollama(model="mistral")

# ==========================================================
# STEP 8 - QUESTION LOOP
# ==========================================================

print("\nRAG Assistant Started")
print("Type 'exit' to quit.\n")

while True:

    question = input("Question: ")

    if question.lower() == "exit":
        print("Goodbye!")
        break

    # ======================================================
    # STEP 9 - EMBED USER QUESTION
    # ======================================================

    query_embedding = embedding_model.encode(
        [question]
    )

    query_embedding = np.array(
        query_embedding
    ).astype("float32")

    # ======================================================
    # STEP 10 - VECTOR SEARCH
    # ======================================================

    k = 3

    distances, indices = index.search(
        query_embedding,
        k
    )

    print("\nTop Matching Chunk Indexes:")
    print(indices)

    print("\nSimilarity Distances:")
    print(distances)

    # ======================================================
    # STEP 11 - RETRIEVE TOP CHUNKS
    # ======================================================

    retrieved_chunks = []

    for idx in indices[0]:

        retrieved_chunks.append(
            chunks[idx]
        )

    context = "\n\n".join(
        retrieved_chunks
    )

    # ======================================================
    # STEP 12 - SHOW RETRIEVED CONTEXT
    # ======================================================

    print("\nRetrieved Context")
    print("=" * 60)
    print(context)
    print("=" * 60)

    # ======================================================
    # STEP 13 - BUILD RAG PROMPT
    # ======================================================

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY from the provided context.

If the answer is not available in the context,
say:

"I could not find that information in the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""

    # ======================================================
    # STEP 14 - GENERATE ANSWER
    # ======================================================

    response = llm.invoke(prompt)

    # ======================================================
    # STEP 15 - DISPLAY RESULT
    # ======================================================

    print("\nAI Answer")
    print("-" * 60)
    print(response)
    print("-" * 60)