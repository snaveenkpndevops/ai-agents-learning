from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Sentences
sentences = [
    "I love dogs",
    "Dogs are wonderful pets",
    "Kubernetes manages containers"
]

# Convert to embeddings
embeddings = model.encode(sentences)

# Print vectors
print(embeddings)