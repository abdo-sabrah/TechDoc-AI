
from sentence_transformers import SentenceTransformer
import numpy as np

MODEL_NAME = "intfloat/multilingual-e5-base"

print("=" * 65)
print("MULTILINGUAL EMBEDDING MODEL TEST")
print("=" * 65)

print("\nLoading model:", MODEL_NAME)

model = SentenceTransformer(MODEL_NAME)

print("\nModel loaded successfully.")

texts = [
    "query: ما رقم الجزء الخاص بالعضو الساكن؟",
    "query: What is the stator part number?",
    "passage: B1 stator part number: 141632031",
    "passage: B1 هو رقم الجزء الخاص بالعضو الساكن: 141632031",
]

embeddings = model.encode(
    texts,
    normalize_embeddings=True,
    show_progress_bar=False
)

print("\nEmbedding results:")
print("Number of texts:", len(texts))
print("Embedding shape:", embeddings.shape)
print("Embedding dimensions:", embeddings.shape[1])
print("All values finite:", np.isfinite(embeddings).all())

print("\nSimilarity comparisons:")

arabic_query = embeddings[0]
english_query = embeddings[1]
english_passage = embeddings[2]
arabic_passage = embeddings[3]

print(
    "Arabic query vs Arabic passage:",
    round(float(np.dot(arabic_query, arabic_passage)), 4)
)

print(
    "English query vs English passage:",
    round(float(np.dot(english_query, english_passage)), 4)
)

print(
    "Arabic query vs English passage:",
    round(float(np.dot(arabic_query, english_passage)), 4)
)

print("\n" + "=" * 65)
print("EMBEDDING MODEL TEST COMPLETED")
print("=" * 65)
