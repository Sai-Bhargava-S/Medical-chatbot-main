import os
import requests
from langchain.tools import Tool
from langchain.agents import create_react_agent, AgentExecutor
from langchain import hub
from langchain_huggingface import HuggingFaceEndpoint
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.utilities import WikipediaAPIWrapper
from dotenv import load_dotenv

load_dotenv()

# ── 1. Load your existing FAISS vector store ──────────────────────────────────
def load_faiss():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    db = FAISS.load_local(
        "vectorstore/db_faiss",
        embeddings,
        allow_dangerous_deserialization=True
    )
    return db

# ── 2. Define Tool 1: FAISS local search ──────────────────────────────────────
def faiss_search(query: str) -> str:
    try:
        db = load_faiss()
        docs = db.similarity_search(query, k=3)
        if not docs:
            return "No relevant information found in local medical knowledge base."
        results = "\n\n".join([
            f"Source {i+1}:\n{doc.page_content}"
            for i, doc in enumerate(docs)
        ])
        return f"From local medical knowledge base:\n{results}"
    except Exception as e:
        return f"FAISS search error: {str(e)}"

# ── 3. Define Tool 2: Wikipedia web search ────────────────────────────────────
def web_search(query: str) -> str:
    try:
        wiki = WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1500)
        result = wiki.run(query)
        return f"From Wikipedia/Web:\n{result}"
    except Exception as e:
        return f"Web search error: {str(e)}"

# ── 4. Define Tool 3: OpenFDA Drug Database ───────────────────────────────────
def drug_database_search(query: str) -> str:
    try:
        url = "https://api.fda.gov/drug/label.json"
        params = {
            "search": f'indications_and_usage:"{query}"',
            "limit": 2
        }
        response = requests.get(url, params=params, timeout=10)

        if response.status_code != 200:
            # Fallback: search by brand name
            params = {"search": f'openfda.brand_name:"{query}"', "limit": 2}
            response = requests.get(url, params=params, timeout=10)

        if response.status_code == 200:
            data = response.json()
            results = data.get("results", [])
            if not results:
                return "No drug information found for this query."

            output = "From FDA Drug Database:\n"
            for r in results:
                brand = r.get("openfda", {}).get("brand_name", ["Unknown"])[0]
                indications = r.get("indications_and_usage", ["Not available"])[0][:500]
                warnings = r.get("warnings", ["Not available"])[0][:300]
                output += f"\nDrug: {brand}\nUses: {indications}\nWarnings: {warnings}\n"
            return output
        else:
            return f"Drug database returned status {response.status_code}."
    except Exception as e:
        return f"Drug database error: {str(e)}"

# ── 5. Build the LLM ──────────────────────────────────────────────────────────
def get_llm():
    return HuggingFaceEndpoint(
        repo_id="meta-llama/Meta-Llama-3-8B-Instruct",
        huggingfacehub_api_token=os.environ.get("HF_TOKEN"),
        temperature=0.3,
        max_new_tokens=512,
    )

# ── 6. Assemble the agent ─────────────────────────────────────────────────────
def create_medical_agent():
    tools = [
        Tool(
            name="MedicalKnowledgeBase",
            func=faiss_search,
            description=(
                "Search the local medical encyclopedia for information about "
                "diseases, symptoms, conditions, and treatments. Use this first "
                "for general medical questions."
            )
        ),
        Tool(
            name="WebSearch",
            func=web_search,
            description=(
                "Search Wikipedia and the web for current medical information, "
                "recent research, or topics not found in the local knowledge base."
            )
        ),
        Tool(
            name="DrugDatabase",
            func=drug_database_search,
            description=(
                "Search the FDA drug database for specific drug information "
                "including uses, dosage, side effects, and warnings. Use this "
                "for any questions about medications or drug names."
            )
        ),
    ]

    llm = get_llm()

    # Pull the standard ReAct prompt from LangChain hub
    prompt = hub.pull("hwchase17/react")

    agent = create_react_agent(llm=llm, tools=tools, prompt=prompt)

    agent_executor = AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,           # shows reasoning steps in terminal
        max_iterations=5,       # prevents infinite loops
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )
    return agent_executor