from openai import OpenAI
from pinecone import Pinecone, ServerlessSpec
import os
from dotenv import load_dotenv
load_dotenv()


# 🔴 REPLACE WITH YOUR KEYS
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV")

# Initialize clients
openai_client = OpenAI(api_key=OPENAI_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)

# Sample documents (your knowledge base)
documents = [
    "AI Security protects machine learning models from adversarial attacks",
    "Prompt injection is when attackers manipulate LLM inputs to bypass restrictions",
    "RAG (Retrieval Augmented Generation) combines search with LLM generation",
    "LLM fine-tuning adjusts model weights on custom datasets",
    "AI red teaming tests AI systems for vulnerabilities like jailbreaking",
    "Vector databases store embeddings for semantic similarity search",
    "Embeddings are numerical representations of text meaning",
    "AI governance ensures responsible AI development and compliance",
    "Model poisoning corrupts training data to sabotage AI systems",
    "Zero trust security assumes no user or system is trustworthy by default"
]

def get_embedding(text):
    """Convert text to vector embedding using OpenAI"""
    response = openai_client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def create_pinecone_index():
    """Create Pinecone vector index"""
    index_name = "semantic-search"
    
    # Check if index exists
    if index_name not in pc.list_indexes():
        print("📦 Creating Pinecone index...")
        pc.create_index(
            name=index_name,
            dimension=1536,  # OpenAI embedding dimension
            metric="cosine",
            spec=ServerlessSpec(
                cloud="aws",
                region="us-east-1"
            )
        )
        print("✅ Index created!")
    
    return pc.Index(index_name)

def upload_documents(index):
    """Upload document embeddings to Pinecone"""
    print("📤 Uploading documents to vector database...")
    
    vectors = []
    for i, doc in enumerate(documents):
        embedding = get_embedding(doc)
        vectors.append({
            "id": str(i),
            "values": embedding,
            "metadata": {"text": doc}
        })
    
    # Upsert (upload) vectors
    index.upsert(vectors=vectors)
    print(f"✅ Uploaded {len(vectors)} documents!")

def semantic_search(index, query, top_k=3):
    """Search for similar documents"""
    # Get query embedding
    query_embedding = get_embedding(query)
    
    # Search
    results = index.query(
        vector=query_embedding,
        top_k=top_k,
        include_metadata=True
    )
    
    return results

def main():
    print("🤖 Semantic Search Engine Started!")
    print("Search for concepts like: 'AI security', 'prompt injection', 'RAG'")
    print("Type 'exit' to quit\n")
    print("-" * 50)
    
    # Create index
    index = create_pinecone_index()
    
    # Upload documents (only once)
    upload_documents(index)
    
    # Search loop
    while True:
        query = input("\n🔍 Query: ").strip()
        
        if query.lower() in ['exit', 'quit', 'bye']:
            print("🤖 Goodbye!")
            break
        
        if not query:
            continue
        
        # Search
        results = semantic_search(index, query)
        
        print(f"\n📊 Top {len(results['matches'])} results:")
        print("-" * 50)
        
        for match in results['matches']:
            text = match['metadata']['text']
            score = match['score']
            print(f"Score: {score:.3f} | {text}")
            print("-" * 50)

if __name__ == "__main__":
    main()