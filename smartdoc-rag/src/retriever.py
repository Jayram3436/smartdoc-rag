import numpy as np

def retrieve(chunks, doc_vectors, query_vector, top_k=2):
    scores = doc_vectors @ query_vector

    top_indices = np.argsort(scores)[-top_k:][::-1]

    results = []

    for idx in top_indices:
        results.append(chunks[idx])

    return results