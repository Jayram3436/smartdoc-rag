from fastembed import TextEmbedding
import numpy as np

model = TextEmbedding()

def embed_documents(chunks):
    return np.array(list(model.embed(chunks)))

def embed_query(query):
    return np.array(list(model.embed([query])))[0]