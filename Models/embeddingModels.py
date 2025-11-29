from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en",
)

text = "CUET is called Green Heaven"

embedding_vector = embeddings.embed_query(text)

with open("embeddingModels.txt", "w") as f:
    f.write(len(embedding_vector).__str__())
    f.write("\n")
    f.write(embedding_vector[:10].__str__()) 


# Check Similarity

import numpy as np

reference = "CUET is called Green Heaven"


candidates = [
    "People often call CUET a peaceful green campus.",
    "The university is surrounded by nature and open spaces.",
    "Many students enjoy watching sci-fi movies on weekends.",
]

ref_vec = embeddings.embed_query(reference)

candidate_vecs = [embeddings.embed_query(text) for text in candidates]


def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

for text, vec in zip(candidates, candidate_vecs):
    score = cosine_similarity(ref_vec, vec)
    with open("embeddingModels.txt", "a") as f:
        f.write("\n")
        f.write("--------------------\n")
        f.write(f"Similarity with '{text}': {score:.4f}\n")
    # print(f"Similarity with '{text}': {score:.4f}")