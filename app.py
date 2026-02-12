import streamlit as st
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Load embeddings
embeddings = np.load("embeddings.npy")

# Load documents
with open("documents.txt", "r", encoding="utf-8") as f:
    documents = f.readlines()

# Function to retrieve top K documents
def retrieve_top_k(query_embedding, embeddings, k=10):
    similarities = cosine_similarity(query_embedding.reshape(1, -1), embeddings)[0]
    top_k_indices = similarities.argsort()[-k:][::-1]
    return [(documents[i].strip(), similarities[i]) for i in top_k_indices]

# Placeholder query embedding function (random embedding)
def get_query_embedding(query):
    return np.random.rand(embeddings.shape[1])

# Streamlit UI
st.title("Information Retrieval using Document Embeddings")

query = st.text_input("Enter your query:")

if st.button("Search"):
    if query.strip() == "":
        st.warning("Please enter a query first!")
    else:
        query_embedding = get_query_embedding(query)
        results = retrieve_top_k(query_embedding, embeddings)

        st.write("### Top 10 Relevant Documents:")
        for doc, score in results:
            st.write(f"- **{doc}** (Score: {score:.4f})")
