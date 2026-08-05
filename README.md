# 🌐 Autonomous Multi-Agent Web Research Assistant

An enterprise-ready, stateful **Multi-Agent AI Assistant** powered by **LangGraph**, **Google Gemini 1.5**, **DuckDuckGo Real-Time Web Search**, and **Streamlit**.

Unlike basic LLM wrappers, this system executes an autonomous, multi-stage workflow where specialized agents collaborate via a shared graph state to gather live web context, synthesize facts, author professional reports with citations, and self-evaluate output quality.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-orange)
![LLM](https://img.shields.io/badge/LLM-Google%20Gemini%201.5%20Flash-green?logo=google)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-red?logo=streamlit)
![Database](https://img.shields.io/badge/Database-SQLite-lightgrey?logo=sqlite)

---

## 📸 Overview & Key Features

* **🔍 Real-Time Web Retrieval & Grounding:** Integrates `duckduckgo_search` to fetch live non-parametric web data, preventing model hallucinations.
* **🧠 Decoupled Agent Architecture:**
  * **Research Agent:** Decomposes topics into dynamic queries, executes live searches, and grounds Gemini with raw snippets.
  * **Summarizer Agent:** Synthesizes raw snippets into dense, factual bullet points and key metrics.
  * **Report Writer Agent:** Authors executive-level Markdown reports with embedded source links (`[Title](URL)`).
  * **Critic Agent:** Conducts automated quality audits and outputs **structured JSON** (`score`, `strengths`, `weaknesses`, `suggestions`, `source_eval`).
* **🔗 Provenance & Source Citation Tracking:** Maintains end-to-end URL attribution across the state pipeline.
* **💾 Local SQLite History:** Automatically logs past research runs, audit scores, and analytics KPIs (`database.py`).
* **📊 Modern Dashboard & Visualizer:** Includes metric cards, Graphviz DAG workflow rendering, and formatted export options (`.md` and `.txt`).
* **🎓 Built-in Interview Mode:** Interactive sidebar component explaining LangGraph internals, `StateGraph`, and agent state mutation.

---

## 🏗️ Architecture & Data Flow

```mermaid
graph TD;
    Start([User Input Topic]) --> ResearchAgent[🔍 Research Agent];
    
    subgraph Web Retrieval Loop
        ResearchAgent -->|Query Gen| DDG[DuckDuckGo Search API];
        DDG -->|Raw Snippets & URLs| ResearchAgent;
    end
    
    ResearchAgent -->|State Update: research_data & sources| SummarizerAgent[📝 Summarizer Agent];
    SummarizerAgent -->|State Update: summary| ReportAgent[✍️ Report Writer Agent];
    ReportAgent -->|State Update: final_report| CriticAgent[⚖️ Critic Agent];
    CriticAgent -->|State Update: critic_review & score| SaveDB[(💾 SQLite Database)];
    SaveDB --> End([Streamlit UI / Export]);
