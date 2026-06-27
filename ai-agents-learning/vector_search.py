from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Documents
documents = [
    "Docker is a container platform",
    "Kubernetes manages containers",
    "Python is a programming language"
]

# Convert documents to embeddings
embeddings = model.encode(documents)

# Convert to numpy array
embeddings = np.array(embeddings)

# Create FAISS index
dimension = embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

# Add embeddings to vector DB
index.add(embeddings)

# User query
query = "Container orchestration"

# Convert query to embedding
query_embedding = model.encode([query])

# Search similar documents
k = 2

distances, indices = index.search(
    np.array(query_embedding),
    k
)

print("\nQuery:", query)

print("\nTop Matches:")

for idx in indices[0]:
    print(documents[idx])