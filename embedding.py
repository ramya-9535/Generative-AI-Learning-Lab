from sentence_transformers import util

import dotenv
from sentence_transformers import SentenceTransformer

dotenv.load_dotenv()

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')


def find_closest(query, sentences):
    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)

    closet_index = 0
    closet_score=-1

    for index,vector in enumerate(embeddings):
        similarity = util.cos_sim(vector, query_embedding).item()

        if similarity>closet_score:
            closet_score=similarity
            closet_index=index
    return sentences[closet_index]
      


def main():
    sentences = [
    "That is a happy person",
    "That is a happy dog",
    "That is a very happy person",
    "Today is a sunny day"
    ]
    query='I am feeling great today'
    embeddings = model.encode(sentences)
    query_embedding = model.encode(query)

    results = util.semantic_search(query_embedding, embeddings,top_k=2)
    print(results)
    



if __name__ == "__main__":
    main()