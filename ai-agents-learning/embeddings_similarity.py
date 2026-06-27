from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

model = SentenceTransformer('all-MiniLM-L6-v2')

sentences = [
    "I love dogs",
    "Dogs are amazing animals",
    "Azure manages cloud resources"
]

embeddings = model.encode(sentences)

similarity = cosine_similarity(
    [embeddings[1]],
    [embeddings[2]]
)

print(similarity)