from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

load_dotenv()

embeddings = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


documents = [
    "Virat Kohli is outstanding batsman known for consistency, aggressive batting, excellent fitness, and match-winning performances across international cricket.",
    "Rohit Sharma – A talented opening batsman famous for powerful sixes, elegant stroke play, leadership, and outstanding performances in limited-overs cricket.",
    "MS Dhoni – A legendary wicketkeeper-batsman and captain, celebrated for calm leadership, finishing abilities, tactical acumen, and numerous match-winning innings.",
    "Sachin Tendulkar – A cricketing icon, revered for his impeccable technique, prolific run-scoring, longevity, and numerous records in international cricket.",
    "Kapil Dev – A legendary all-rounder and former captain, known for his aggressive batting, effective bowling, inspirational leadership, and leading India to its first World Cup victory in 1983.",
]

query = "Who is the best batsman in cricket?"

document_embeddings = embeddings.embed_documents(documents)
query_embedding = embeddings.embed_query(query)

scores = cosine_similarity([query_embedding], document_embeddings)

index, score = sorted(list(enumerate(scores)), key=lambda x: x[1])[-1]

print(query)
print(documents[index])
print("Similarity Score:", score)