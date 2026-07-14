import logging
import math
import re
import threading
from typing import List, Dict, Any, Optional
import requests
from bs4 import BeautifulSoup
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import Tool
from services.llm import get_llm, handle_llm_error
from services.retriever import search_similar_documents
from duckduckgo_search import DDGS

logger = logging.getLogger(__name__)

# Thread-local storage to isolate retrieved documents per request/thread
thread_local_data = threading.local()

def get_current_citations() -> List[Dict[str, Any]]:
    if not hasattr(thread_local_data, "citations"):
        thread_local_data.citations = []
    return thread_local_data.citations

def clear_current_citations() -> None:
    thread_local_data.citations = []

# --- Tool 1: Document Search ---
def get_doc_search_tool(embedding_provider: str) -> Tool:
    def doc_search_func(query: str) -> str:
        logger.info(f"Tool Document Search invoked with query: {query}")
        # Search similar documents in hybrid index
        docs = search_similar_documents(query, k=4, embedding_provider=embedding_provider)
        if not docs:
            return "No relevant documents found in the database. Tell the user to upload related files or try a web search."
        
        formatted = []
        citations = get_current_citations()
        seen_texts = {c["chunk_text"] for c in citations}
        
        for doc in docs:
            file_name = doc.metadata.get("file_name", "unknown")
            page = doc.metadata.get("page", 1)
            text = doc.page_content
            
            ref_id = len(citations) + 1
            formatted.append(f"[Source {ref_id} - File: {file_name}, Page: {page}]\n{text}")
            
            if text not in seen_texts:
                citations.append({
                    "ref_id": ref_id,
                    "file_name": file_name,
                    "page_number": page,
                    "chunk_text": text
                })
                seen_texts.add(text)
                
        return "\n\n".join(formatted)

    return Tool(
        name="Document Search",
        func=doc_search_func,
        description="Searches the uploaded document index. Use this tool when the query refers to files, reports, or documents uploaded by the user."
    )

# --- Tool 2: Web Search ---
def web_search_func(query: str) -> str:
    logger.info(f"Tool Web Search invoked with query: {query}")
    
    # 1. Try DuckDuckGo API
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
            if results:
                formatted = []
                for i, r in enumerate(results):
                    snippet = r['body'][:300] + "..." if len(r['body']) > 300 else r['body']
                    formatted.append(f"Result {i+1}:\nTitle: {r['title']}\nSnippet: {snippet}\nURL: {r['href']}")
                logger.info("Web Search DDG API query succeeded.")
                return "\n\n".join(formatted)
    except Exception as api_err:
        logger.warning(f"Web Search DDG API failed: {str(api_err)}. Trying DuckDuckGo HTML fallback...")

    # Shared browser headers
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.5"
    }

    # 2. Try DuckDuckGo HTML Fallback
    try:
        url = f"https://html.duckduckgo.com/html/?q={requests.utils.quote(query)}"
        response = requests.get(url, headers=headers, timeout=8)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, "html.parser")
            results = soup.find_all("div", class_="result")
            if results:
                formatted = []
                for i, r in enumerate(results[:3]):
                    title_el = r.find("a", class_="result__a")
                    snippet_el = r.find("a", class_="result__snippet")
                    title = title_el.text.strip() if title_el else "No Title"
                    link = title_el["href"] if title_el and "href" in title_el.attrs else ""
                    
                    if link.startswith("//duckduckgo.com/l/?uddg="):
                        from urllib.parse import urlparse, parse_qs, unquote
                        try:
                            parsed = urlparse("https:" + link)
                            query_params = parse_qs(parsed.query)
                            if "uddg" in query_params:
                                link = unquote(query_params["uddg"][0])
                        except Exception:
                            pass
                    elif link.startswith("/l/?uddg="):
                        from urllib.parse import urlparse, parse_qs, unquote
                        try:
                            parsed = urlparse("https://duckduckgo.com" + link)
                            query_params = parse_qs(parsed.query)
                            if "uddg" in query_params:
                                link = unquote(query_params["uddg"][0])
                        except Exception:
                            pass
                    
                    snippet = snippet_el.text.strip() if snippet_el else "No Snippet"
                    snippet = snippet[:300] + "..." if len(snippet) > 300 else snippet
                    formatted.append(f"Result {i+1}:\nTitle: {title}\nSnippet: {snippet}\nURL: {link}")
                logger.info("Web Search DuckDuckGo HTML fallback succeeded.")
                return "\n\n".join(formatted)
        logger.warning("DuckDuckGo HTML fallback failed or blocked. Trying Google HTML fallback...")
    except Exception as ddg_html_err:
        logger.warning(f"DuckDuckGo HTML fallback error: {str(ddg_html_err)}. Trying Google HTML fallback...")

    # 3. Try Google HTML Fallback
    try:
        url = f"https://www.google.com/search?q={requests.utils.quote(query)}"
        response = requests.get(url, headers=headers, timeout=8)
        if response.status_code == 200:
            soup = BeautifulSoup(response.text, "html.parser")
            h3s = soup.find_all("h3")
            if h3s:
                results = []
                for i, h3 in enumerate(h3s[:3]):
                    title = h3.text.strip()
                    a_el = h3.find_parent("a") or h3.find_previous("a") or h3.find_next("a")
                    link = a_el["href"] if a_el and "href" in a_el.attrs else ""
                    if link.startswith("/url?q="):
                        link = link.split("/url?q=")[1].split("&")[0]
                    
                    snippet = ""
                    parent_g = h3.find_parent(class_="g") or h3.find_parent(class_="MjjYud")
                    if parent_g:
                        snippet_el = parent_g.find(class_="VwiC3b") or parent_g.find(class_="yDAB1d")
                        if snippet_el:
                            snippet = snippet_el.text.strip()
                    if not snippet:
                        snippet = "No description available."
                    snippet = snippet[:300] + "..." if len(snippet) > 300 else snippet
                    results.append(f"Result {i+1}:\nTitle: {title}\nSnippet: {snippet}\nURL: {link}")
                logger.info("Web Search Google HTML fallback succeeded.")
                return "\n\n".join(results)
    except Exception as google_err:
        logger.warning(f"Google HTML fallback error: {str(google_err)}")

    # 4. Try Wikipedia API Fallback
    try:
        wiki_url = f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={requests.utils.quote(query)}&format=json"
        response = requests.get(wiki_url, headers=headers, timeout=8)
        if response.status_code == 200:
            data = response.json()
            search_results = data.get("query", {}).get("search", [])
            if search_results:
                formatted = []
                for i, r in enumerate(search_results[:3]):
                    title = r.get("title")
                    snippet = r.get("snippet", "")
                    clean_snippet = re.sub(r'<[^>]*>', '', snippet)
                    clean_snippet = clean_snippet[:300] + "..." if len(clean_snippet) > 300 else clean_snippet
                    link = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
                    formatted.append(f"Result {i+1}:\nTitle: {title}\nSnippet: {clean_snippet}\nURL: {link}")
                logger.info("Web Search Wikipedia API fallback succeeded.")
                return "\n\n".join(formatted)
    except Exception as wiki_err:
        logger.error(f"Wikipedia fallback failed: {str(wiki_err)}")

    return "Web search failed. All search engines are currently unreachable."

web_search_tool = Tool(
    name="Web Search",
    func=web_search_func,
    description="Searches the web using DuckDuckGo. Use this tool for queries about current events, weather, news, or general knowledge not in the uploaded documents."
)

# --- Tool 3: Calculator ---
def calc_func(expression: str) -> str:
    logger.info(f"Tool Calculator invoked with expression: {expression}")
    allowed_chars = "0123456789+-*/.%()[]** "
    cleaned = "".join(c for c in expression if c in allowed_chars)
    
    try:
        import numexpr
        result = numexpr.evaluate(cleaned).item()
        return f"Result: {result}"
    except Exception:
        try:
            safe_dict = {
                "sin": math.sin, "cos": math.cos, "tan": math.tan,
                "sqrt": math.sqrt, "log": math.log, "exp": math.exp,
                "pi": math.pi, "e": math.e
            }
            words = re.findall(r'[a-zA-Z]+', cleaned)
            for word in words:
                if word not in safe_dict:
                    return f"Calculation blocked: unsafe identifier '{word}' detected."
            
            result = eval(cleaned, {"__builtins__": None}, safe_dict)
            return f"Result: {result}"
        except Exception as e:
            return f"Calculator error: {str(e)}"

calc_tool = Tool(
    name="Calculator",
    func=calc_func,
    description="Performs simple mathematical calculations. Input must be a valid mathematical formula like '4 * 2.5' or 'sqrt(9)'."
)

# ReAct Agent Prompt Template
agent_template = """You are a highly capable AI Knowledge Assistant. You help users answer queries by searching their uploaded files, querying the web, or calculating math expressions.

Tool Selection Guidelines:
- If the user asks about their uploaded files, resume, documents, or private personal data, use 'Document Search' directly. Do NOT use Web Search for private files.
- If the user asks about general knowledge, news, current events, web topics, or public facts (e.g. current prime ministers, weather, public websites), use 'Web Search' directly. Do NOT waste time using Document Search first.
- Use 'Calculator' for mathematical expressions.

You have access to the following tools:

{tools}

To use a tool, you MUST use the exact format below:

Thought: Do I need to use a tool? Yes
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action

When you have the final answer, or if you do not need to use a tool, you MUST use this format:

Thought: Do I need to use a tool? No
Final Answer: [your response here]

Important regarding citations: If you used 'Document Search', you MUST include inline citations like [Source 1], [Source 2], etc., matching the source headers returned by the tool.

Previous Chat History:
{chat_history}

Current Question: {input}
Thought: {agent_scratchpad}"""

prompt = PromptTemplate.from_template(agent_template)

def run_agent(
    query: str,
    provider: str = "gemini",
    model: str = "gemini-2.5-flash",
    chat_history: Optional[List[Dict[str, str]]] = None,
    embedding_provider: str = "google"
) -> Dict[str, Any]:
    """
    Executes the ReAct agent for the user query, taking history and model selection into account.
    Returns a dict with 'answer', 'citations', and 'intermediate_steps'.
    """
    clear_current_citations()
    
    # 1. Prepare history string
    history_lines = []
    if chat_history:
        for msg in chat_history[-6:]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            history_lines.append(f"{role.capitalize()}: {content}")
    history_str = "\n".join(history_lines)
    
    # 2. Get dynamic tools based on embedding provider
    doc_search_tool = get_doc_search_tool(embedding_provider)
    tools = [doc_search_tool, web_search_tool, calc_tool]
    
    try:
        # Get LLM client dynamically
        llm = get_llm(provider=provider, model=model, temperature=0.0)
        
        agent = create_react_agent(llm, tools, prompt)
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors=True,
            max_iterations=5,
            return_intermediate_steps=True
        )
        
        response = agent_executor.invoke({
            "input": query,
            "chat_history": history_str
        })
        
        # 3. Parse intermediate steps for reasoning tracing
        intermediate_steps_formatted = []
        for action, observation in response.get("intermediate_steps", []):
            log = action.log
            # Extract thought snippet
            thought = ""
            if "Thought:" in log:
                thought = log.split("Thought:")[-1].split("Action:")[0].strip()
            else:
                thought = log.strip()
                
            intermediate_steps_formatted.append({
                "thought": thought,
                "tool": action.tool,
                "tool_input": action.tool_input,
                "observation": str(observation)
            })
            
        output_text = response.get("output", "Could not retrieve an answer from the agent.")
        
        return {
            "answer": output_text.strip(),
            "citations": get_current_citations(),
            "intermediate_steps": intermediate_steps_formatted
        }
    except Exception as e:
        logger.error(f"Agent execution failed: {str(e)}", exc_info=True)
        friendly_error = handle_llm_error(e, provider, model)
        return {
            "answer": f"An error occurred during agent processing: {friendly_error}",
            "citations": [],
            "intermediate_steps": []
        }
