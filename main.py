import streamlit as st
import arxiv
from langchain_community.vectorstores import FAISS
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_mistralai.embeddings import MistralAIEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from collections import Counter
import re

# ------------------------------------------------------------
# 🔐 API KEY (stored securely in .streamlit/secrets.toml)
# ------------------------------------------------------------
# Example secrets.toml:
# MISTRAL_API_KEY = "your_real_key_here"

MISTRAL_API_KEY = st.secrets["MISTRAL_API_KEY"]

# ------------------------------------------------------------
# 🧠 Streamlit UI Configuration
# ------------------------------------------------------------
st.set_page_config(page_title="Scientific Research Assistant", layout="wide")
st.title("🧪 Scientific Research Assistant (SciAgent)")

# Sidebar Settings
with st.sidebar:
    st.header("⚙️ Settings")
    max_results = st.slider("Papers to analyze", 1, 10, 5)
    temperature = st.slider("Model creativity", 0.0, 1.0, 0.3)

# ------------------------------------------------------------
# 🧩 Initialize Mistral components (using chosen temperature)
# ------------------------------------------------------------
llm = ChatMistralAI(
    model="mistral-small",
    temperature=temperature,
    mistral_api_key=MISTRAL_API_KEY
)

embeddings = MistralAIEmbeddings(
    model="mistral-embed",
    mistral_api_key=MISTRAL_API_KEY
)

# ------------------------------------------------------------
# 🧠 Reasoning Prompt Template
# ------------------------------------------------------------
reasoning_prompt = PromptTemplate.from_template("""
You are a scientific research assistant. Analyze the provided research papers and answer the question thoroughly.

For each source used:
1. Explain the relevance of the paper to the question
2. Cite the title and publication details
3. Describe how the paper contributes to the answer

Context:
{context}

Question: {question}

Provide a detailed answer with proper citations in markdown format:
""")

# ------------------------------------------------------------
# 🔎 ArXiv Search (with compatibility + error handling)
# ------------------------------------------------------------
def search_arxiv(query, max_results=5):
    try:
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.Relevance
        )

        client = arxiv.Client()
        results = list(client.results(search))

        papers = []
        for result in results:
            papers.append({
                "title": result.title,
                "summary": result.summary,
                "url": result.entry_id,
                "authors": [author.name for author in result.authors],
                "published": result.published.strftime("%Y-%m-%d") if result.published else "N/A"
            })
        return papers
    except Exception as e:
        st.error(f"❌ arXiv search error: {str(e)}")
        return []

# ------------------------------------------------------------
# 📚 Build Vector Store with pseudo-keywords
# ------------------------------------------------------------
def build_vector_store(papers):
    try:
        texts = []
        metadatas = []

        for paper in papers:
            title = paper["title"]
            abstract = paper["summary"]

            # Extract simple pseudo-keywords
            words = re.findall(r'\w+', (title + " " + abstract).lower())
            stopwords = set([
                "the", "and", "is", "in", "of", "to", "we", "for", "with", "this",
                "a", "on", "by", "an", "be", "are", "that", "as", "from"
            ])
            filtered = [w for w in words if w not in stopwords and len(w) > 2]
            keywords = ", ".join([w for w, _ in Counter(filtered).most_common(5)])

            full_text = f"Title: {title}\nKeywords: {keywords}\nAbstract: {abstract}"
            texts.append(full_text)

            metadatas.append({
                "title": title,
                "url": paper["url"],
                "authors": ", ".join(paper["authors"]),
                "published": paper["published"]
            })

        return FAISS.from_texts(
            texts=texts,
            embedding=embeddings,
            metadatas=metadatas
        )

    except Exception as e:
        st.error(f"❌ Vector store creation error: {str(e)}")
        return None

# ------------------------------------------------------------
# 🔁 Build QA Chain
# ------------------------------------------------------------
def build_qa_chain(vstore):
    try:
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vstore.as_retriever(search_type="similarity", search_kwargs={"k": 3}),
            chain_type_kwargs={"prompt": reasoning_prompt},
            return_source_documents=True
        )
    except Exception as e:
        st.error(f"❌ QA Chain setup failed: {str(e)}")
        return None

# ------------------------------------------------------------
# 💬 Main Interface
# ------------------------------------------------------------
query = st.text_input("🔍 Enter your scientific question:", 
                     placeholder="E.g., Recent advancements in CRISPR technology?")

if st.button("🔬 Analyze Research") and query:
    with st.spinner("🔎 Searching arXiv and analyzing papers..."):
        papers = search_arxiv(query, max_results)
        
        if not papers:
            st.error("No relevant papers found. Try a different query.")
        else:
            st.info(f"Analyzing {len(papers)} papers...")
            vstore = build_vector_store(papers)
            
            if vstore:
                qa_chain = build_qa_chain(vstore)
                if qa_chain:
                    try:
                        result = qa_chain.invoke({"input": query})
                        
                        st.subheader("🧠 Research Summary")
                        st.markdown(result.get("result", "_No result returned._"))

                        st.subheader("📚 Source Papers")
                        for i, doc in enumerate(result.get("source_documents", []), 1):
                            meta = doc.metadata
                            st.markdown(f"""
                            **Paper {i}: [{meta.get('title', 'Untitled')}]({meta.get('url', '')})**  
                            *Authors*: {meta.get('authors', 'N/A')}  
                            *Published*: {meta.get('published', 'N/A')}  
                            """)
                    except Exception as e:
                        st.error(f"❌ Analysis failed: {str(e)}")
