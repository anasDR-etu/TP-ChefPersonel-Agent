from dotenv import load_dotenv
from typing import Dict, Any

from langchain_ollama import ChatOllama
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

from tavily import TavilyClient


load_dotenv()

# =====================
# 1. Model
# =====================

model = ChatOllama(
    model="llama3.2:3b",
    temperature=0
)

# =====================
# 2. RAG
# =====================

loader = TextLoader("recettes.txt", encoding="utf-8")
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

chunks = text_splitter.split_documents(documents)

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = InMemoryVectorStore(embeddings)
vector_store.add_documents(chunks)


@tool
def rag_recipe_search(query: str) -> str:
    """Search recipes from local cooking knowledge base."""
    results = vector_store.similarity_search(query, k=2)

    if not results:
        return "No recipe found in local knowledge base."

    return "\n\n".join([doc.page_content for doc in results])


# =====================
# 3. Web Search
# =====================

tavily_client = TavilyClient()


@tool
def web_search(query: str) -> Dict[str, Any]:
    """Search the web for recipes, cooking techniques, or ingredient associations."""
    return tavily_client.search(query)


# =====================
# 4. System Prompt
# =====================

system_prompt = """
Tu es un chef cuisinier personnel intelligent.

Objectifs:
- recevoir les ingrédients disponibles dans le réfrigérateur
- mémoriser les préférences de l'utilisateur
- utiliser rag_recipe_search pour chercher dans les recettes locales
- utiliser web_search si les connaissances locales ne suffisent pas
- proposer un ou plusieurs plats adaptés aux ingrédients

Règles:
- Réponds toujours en français
- Respecte les préférences alimentaires de l'utilisateur
- Ne propose pas un ingrédient absent sauf si tu dis clairement qu'il est optionnel
- Donne des étapes simples
- Si possible, propose une recette économique et rapide

Format:
1. Plat proposé
2. Pourquoi ce plat convient
3. Ingrédients utilisés
4. Étapes simples
5. Conseil du chef
"""

# =====================
# 5. Agent with Memory
# =====================

agent = create_agent(
    model=model,
    tools=[rag_recipe_search, web_search],
    system_prompt=system_prompt,
    checkpointer=InMemorySaver()
)

config = {"configurable": {"thread_id": "user_1"}}


# =====================
# 6. Conversation
# =====================

response = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="Je suis végétarien et je n'aime pas les plats trop épicés."
            )
        ]
    },
    config
)

print("\n--- Memory saved ---")
print(response["messages"][-1].content)

response = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="J'ai dans mon frigo: tomates, œufs, fromage, riz, oignon. Propose-moi un plat."
            )
        ]
    },
    config
)

print("\n--- Recipe suggestion ---")
print(response["messages"][-1].content)

response = agent.invoke(
    {
        "messages": [
            HumanMessage(
                content="Tu te rappelles de mes préférences alimentaires ?"
            )
        ]
    },
    config
)

print("\n--- Memory test ---")
print(response["messages"][-1].content)