# 🧪 Scientific Research Assistant (SciAgent)

An intelligent research assistant powered by **Mistral AI**, **LangChain**, and **ArXiv**, built with **Streamlit**.  
It helps you search, summarize, and analyze the most relevant scientific papers — all in one interactive interface.

---

## 🚀 Features

- 🔍 **ArXiv Integration** — Fetches the most relevant research papers automatically.  
- 🧠 **Mistral-Powered Reasoning** — Uses `ChatMistralAI` and `Mistral Embeddings` for deep scientific analysis.  
- 📚 **Semantic Search with FAISS** — Vectorizes and retrieves papers for context-aware answers.  
- 🎨 **Interactive UI** — Built with Streamlit (sliders, progress spinner, markdown summaries).  
- 🔐 **Secure API Handling** — Uses `st.secrets` to store Mistral API key safely.  

---

## 🧩 Tech Stack

| Component | Library |
|------------|----------|
| UI | [Streamlit](https://streamlit.io) |
| LLM | [Mistral AI](https://mistral.ai) |
| Framework | [LangChain](https://www.langchain.com) |
| Database | [FAISS](https://faiss.ai) |
| Research Source | [arXiv API](https://arxiv.org/help/api) |

---

## ⚙️ Installation

### 1️⃣ Clone the repository
```bash
git clone https://github.com/jokhioyousif/sciagent.git
cd sciagent
