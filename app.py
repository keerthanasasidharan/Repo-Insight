import os
import shutil
import streamlit as st
from langchain_community.document_loaders import GitLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_chroma import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

# Streamlit Page Setup
st.set_page_config(
    page_title="RepoInsight AI - Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State variables
if "user_logged_in" not in st.session_state:
    st.session_state.user_logged_in = False
if "view" not in st.session_state:
    st.session_state.view = "dashboard"
if "projects" not in st.session_state:
    st.session_state.projects = {}
if "active_project" not in st.session_state:
    st.session_state.active_project = None
if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {}
if "google_api_key" not in st.session_state:
    st.session_state.google_api_key = ""
if "custom_system_prompt" not in st.session_state:
    st.session_state.custom_system_prompt = (
        "You are RepoInsight AI, a world-class software architect and programmer.\n"
        "Your goal is to answer developer questions about the codebase strictly utilizing the context fragments provided.\n"
        "Each context fragment is a chunk of code or text from the repository. "
        "When replying, explicitly reference the filenames and code sections where applicable.\n"
        "If you cannot find the answer in the provided context or code, state clearly and exactly what specific files, functions, or context is missing from the indexed data.\n\n"
        "Context:\n{context}"
    )
if "show_create_form" not in st.session_state:
    st.session_state.show_create_form = False

# Premium CSS for Dark Theme and Custom UI Elements
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@500;700;800&display=swap');
        
        /* Global Reset & Dark Theme */
        html, body, [data-testid="stAppViewContainer"] {
            background-color: #0d0e12 !important;
            color: #e2e8f0 !important;
            font-family: 'Inter', sans-serif !important;
        }
        
        /* Sidebar Styling */
        [data-testid="stSidebar"] {
            background-color: #12131a !important;
            border-right: 1px solid #1f222e !important;
        }
        
        /* Custom Titles */
        .app-title {
            font-family: 'Outfit', sans-serif;
            font-weight: 800;
            background: linear-gradient(135deg, #818cf8 0%, #c084fc 50%, #f472b6 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.2rem;
            margin-bottom: 5px;
        }
        
        /* Buttons styling */
        .stButton>button {
            border-radius: 8px !important;
            font-weight: 600 !important;
            transition: all 0.2s ease-in-out !important;
        }
        
        /* Primary/Gradient Action Button */
        div.stButton > button:first-child {
            background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 100%) !important;
            color: white !important;
            border: none !important;
        }
        
        div.stButton > button:hover {
            opacity: 0.9 !important;
            transform: translateY(-1px) !important;
        }
        
        /* Login card styling */
        .login-card {
            background-color: #161824;
            border: 1px solid #2e324d;
            border-radius: 16px;
            padding: 40px;
            margin: 50px auto;
            max-width: 450px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3), 0 8px 10px -6px rgba(0, 0, 0, 0.3);
            text-align: center;
        }
        
        /* Sidebar active project tabs */
        .project-tab {
            display: flex;
            align-items: center;
            padding: 10px 14px;
            border-radius: 8px;
            margin-bottom: 6px;
            cursor: pointer;
            border: 1px solid transparent;
            transition: all 0.2s ease;
        }
        .project-tab:hover {
            background-color: #1c1e2d;
            border-color: #2e324d;
        }
        .project-tab.active {
            background-color: #24283d;
            border-color: #4f46e5;
            font-weight: 600;
        }
        
        /* Chat elements styling */
        .stChatMessage {
            background-color: #141622 !important;
            border-radius: 12px !important;
            padding: 16px !important;
            margin-bottom: 12px !important;
            border: 1px solid #1f2235 !important;
        }
        
        .sources-container {
            background-color: #181a29;
            padding: 12px 16px;
            border-left: 3px solid #818cf8;
            margin-top: 10px;
            border-radius: 6px;
            font-size: 0.85rem;
            border: 1px solid #23273f;
            border-left: 3px solid #818cf8;
        }
        
        .source-tag {
            background-color: #21253b;
            color: #a5b4fc;
            padding: 3px 8px;
            border-radius: 4px;
            font-family: 'Courier New', Courier, monospace;
            display: inline-block;
            margin: 3px;
            font-size: 0.8rem;
            border: 1px solid #31375c;
        }
    </style>
""", unsafe_allow_html=True)

# Extension mapping to Language enum for language-aware chunking
EXTENSION_MAP = {
    ".py": Language.PYTHON,
    ".js": Language.JS,
    ".ts": Language.TS,
    ".java": Language.JAVA,
    ".cpp": Language.CPP,
    ".c": Language.C,
    ".go": Language.GO,
    ".rs": Language.RUST,
    ".md": Language.MARKDOWN,
    ".html": Language.HTML,
    ".ipynb": Language.PYTHON
}

def extract_repo_name(url):
    """Helper to extract repository name from public git URL."""
    try:
        parts = url.rstrip("/").split("/")
        if parts:
            name = parts[-1]
            if name.endswith(".git"):
                name = name[:-4]
            return name
        return "unknown_repo"
    except Exception:
        return "invalid_repo"

def process_and_index_repo(repo_name, repo_url, branch, api_key):
    """Downloads public repository, splits structurally, and loads into ChromaDB."""
    temp_path = f"./temp_repo/{repo_name}"
    db_path = f"./chroma_db/{repo_name}"
    
    # Safe cleanup
    for path in [temp_path, db_path]:
        if os.path.exists(path):
            try:
                shutil.rmtree(path)
            except Exception as e:
                st.warning(f"Could not remove directory {path}: {e}")
    
    # 1. Clone & Load using GitLoader
    with st.spinner("Cloning repository and loading files..."):
        try:
            def file_filter(file_path):
                valid_extensions = {
                    '.py', '.js', '.ts', '.java', '.cpp', '.c', '.h', '.hpp',
                    '.go', '.rs', '.md', '.html', '.css', '.json', '.txt',
                    '.yml', '.yaml', '.toml', '.xml', '.sql', '.sh'
                }
                return os.path.splitext(file_path)[1].lower() in valid_extensions

            loader = GitLoader(
                clone_url=repo_url,
                repo_path=temp_path,
                branch=branch,
                file_filter=file_filter
            )
            documents = loader.load()
        except Exception as e:
            st.error(f"Error loading git repository: {e}")
            return False
            
    if not documents:
        st.error("No compatible text files found in the repository.")
        return False
        
    # 2. Structural Chunking
    with st.spinner(f"Splitting {len(documents)} source files using language-aware splitters..."):
        split_docs = []
        for doc in documents:
            file_path = doc.metadata.get("file_path", "")
            ext = os.path.splitext(file_path)[1].lower() if file_path else ""
            
            # Use language-specific splitter if available, otherwise fallback
            if ext in EXTENSION_MAP:
                splitter = RecursiveCharacterTextSplitter.from_language(
                    language=EXTENSION_MAP[ext],
                    chunk_size=1200,
                    chunk_overlap=150
                )
            else:
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=1200,
                    chunk_overlap=150
                )
            
            chunks = splitter.split_documents([doc])
            split_docs.extend(chunks)
            
    # 3. Vector Embeddings and Chroma DB Storage
    with st.spinner(f"Indexing code chunks into database..."):
        try:
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=api_key
            )
            vectorstore = Chroma.from_documents(
                documents=split_docs,
                embedding=embeddings,
                persist_directory=db_path
            )
            return True
        except Exception as e:
            st.error(f"Failed to create vector database: {e}")
            return False

def get_vectorstore(repo_name, api_key):
    """Helper to fetch Chroma DB instance dynamically."""
    db_path = f"./chroma_db/{repo_name}"
    if os.path.exists(db_path) and api_key:
        try:
            embeddings = GoogleGenerativeAIEmbeddings(
                model="models/embedding-001",
                google_api_key=api_key
            )
            return Chroma(
                persist_directory=db_path,
                embedding_function=embeddings
            )
        except Exception:
            return None
    return None

# ==================== RENDER: LOGIN GATE ====================
if not st.session_state.user_logged_in:
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown('<div class="login-card">', unsafe_allow_html=True)
    st.markdown('<div class="app-title">RepoInsight AI</div>', unsafe_allow_html=True)
    st.markdown('<p style="color: #94a3b8; font-size: 1rem; margin-bottom: 25px;">Enterprise Codebase Intelligence & RAG Platform</p>', unsafe_allow_html=True)
    
    username = st.text_input("Username", placeholder="admin")
    password = st.text_input("Password", type="password", placeholder="••••••••")
    
    if st.button("Sign In"):
        if username == "admin" and password == "password":
            st.session_state.user_logged_in = True
            st.rerun()
        else:
            st.error("Invalid credentials. Try admin / password.")
            
    st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

# ==================== RENDER: APPLICATION DASHBOARD ====================
# Render Sidebar
with st.sidebar:
    st.markdown('<div class="app-title">RepoInsight AI</div>', unsafe_allow_html=True)
    st.markdown("<p style='color: #64748b; font-size: 0.85rem; margin-top: -10px; margin-bottom: 20px;'>v2.0 Professional</p>", unsafe_allow_html=True)
    st.markdown("<hr style='margin: 10px 0; border-color: #1f2230;'>", unsafe_allow_html=True)
    
    # Check current sidebar view routing
    if st.session_state.view == "settings":
        st.subheader("⚙️ Settings")
        
        # Google API Key setup
        st.session_state.google_api_key = st.text_input(
            "Google Gemini API Key",
            value=st.session_state.google_api_key,
            type="password",
            placeholder="AIzaSy...",
            help="Required for embeddings and inference model queries"
        )
        
        # Tailor AI Prompt Personality
        st.session_state.custom_system_prompt = st.text_area(
            "Tailor AI (System Prompt)",
            value=st.session_state.custom_system_prompt,
            height=150,
            help="Define the custom developer instruction set for the model personality"
        )
        
        # Navigation back
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("← Back to Projects", use_container_width=True):
            st.session_state.view = "dashboard"
            st.rerun()
            
        # Logout
        if st.button("Logout", use_container_width=True):
            # Reset session state completely
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()
            
    else:
        # Standard View: Projects & Ingestion
        # 1. Project Ingestion Toggle Button
        if st.button("➕ Create Project", use_container_width=True):
            st.session_state.show_create_form = not st.session_state.show_create_form
            st.rerun()
            
        if st.session_state.show_create_form:
            st.markdown('<div style="background-color: #161824; padding: 15px; border-radius: 8px; margin: 10px 0; border: 1px solid #2e324d;">', unsafe_allow_html=True)
            new_url = st.text_input("GitHub URL", placeholder="https://github.com/...")
            new_branch = st.text_input("Branch", value="main")
            
            if st.button("Start Ingestion", use_container_width=True):
                if not st.session_state.google_api_key:
                    st.error("Please configure your Google Gemini API Key in Settings first!")
                elif not new_url:
                    st.error("Please enter a valid GitHub URL!")
                else:
                    repo_name = extract_repo_name(new_url)
                    success = process_and_index_repo(repo_name, new_url, new_branch, st.session_state.google_api_key)
                    if success:
                        st.session_state.projects[repo_name] = {
                            "url": new_url,
                            "branch": new_branch,
                            "local_path": f"./chroma_db/{repo_name}"
                        }
                        st.session_state.chat_histories[repo_name] = []
                        st.session_state.active_project = repo_name
                        st.session_state.show_create_form = False
                        st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
            
        st.markdown("<br><p style='color: #94a3b8; font-weight: 600; font-size: 0.85rem;'>ACTIVE PROJECTS</p>", unsafe_allow_html=True)
        
        # 2. Render Project List
        if not st.session_state.projects:
            st.markdown("<p style='color: #64748b; font-size: 0.85rem; font-style: italic;'>No projects created yet. Click '+ Create Project' above.</p>", unsafe_allow_html=True)
        else:
            for proj_name in st.session_state.projects.keys():
                is_active = (proj_name == st.session_state.active_project)
                active_class = "active" if is_active else ""
                
                # We render clickable selection buttons for project routing
                if st.button(f"📁 {proj_name}", key=f"btn_{proj_name}", use_container_width=True):
                    st.session_state.active_project = proj_name
                    st.rerun()
                    
        # 3. Static Bottom Info and settings trigger
        st.markdown("<div style='position: fixed; bottom: 15px; width: 230px;'>", unsafe_allow_html=True)
        st.markdown("<hr style='margin: 10px 0; border-color: #1f2230;'>", unsafe_allow_html=True)
        cols = st.columns([3, 1])
        with cols[0]:
            st.markdown("<span style='font-size: 0.9rem; color: #a0aec0;'>👤 Admin User</span>", unsafe_allow_html=True)
        with cols[1]:
            if st.button("⚙️", help="Settings"):
                st.session_state.view = "settings"
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

# Main Dashboard Frame
if not st.session_state.active_project:
    st.markdown("<div style='text-align: center; margin-top: 150px;'>", unsafe_allow_html=True)
    st.markdown("<span style='font-size: 4rem;'>📂</span>", unsafe_allow_html=True)
    st.markdown("<h3>Welcome to RepoInsight AI</h3>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94a3b8; max-width: 500px; margin: 0 auto;'>Configure your Google API key in Settings (bottom left gear icon ⚙️), then hit '+ Create Project' in the sidebar to download and index a repository.</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
else:
    active_name = st.session_state.active_project
    active_proj_data = st.session_state.projects[active_name]
    
    # Header area
    st.markdown(f"<h2>📁 Project: {active_name}</h2>", unsafe_allow_html=True)
    st.markdown(f"<p style='color: #64748b; margin-top: -10px; font-size: 0.9rem;'>Indexing Source: {active_proj_data['url']} | Branch: {active_proj_data['branch']}</p>", unsafe_allow_html=True)
    st.markdown("<hr style='margin: 15px 0; border-color: #1f2230;'>", unsafe_allow_html=True)
    
    # Check if Gemini key is available
    if not st.session_state.google_api_key:
        st.info("⚠️ Please configure your Google Gemini API Key in the Settings panel (⚙️ at bottom left) to chat with this codebase.")
    else:
        # Load local database
        vectorstore = get_vectorstore(active_name, st.session_state.google_api_key)
        
        if not vectorstore:
            st.error("Error loading local database index for this project.")
        else:
            # Load specific project history
            chat_history = st.session_state.chat_histories.get(active_name, [])
            
            # Display history
            for msg in chat_history:
                with st.chat_message(msg["role"]):
                    st.write(msg["content"])
                    if msg.get("sources"):
                        st.markdown('<div class="sources-container"><b>Cited Files:</b><br>' + 
                                    "".join([f'<span class="source-tag">{src}</span>' for src in msg["sources"]]) + 
                                    '</div>', unsafe_allow_html=True)
                                    
            # Chat query input
            if query := st.chat_input("Query codebase structure..."):
                with st.chat_message("user"):
                    st.write(query)
                chat_history.append({"role": "user", "content": query})
                st.session_state.chat_histories[active_name] = chat_history
                
                with st.chat_message("assistant"):
                    with st.spinner("Analyzing codebase architecture..."):
                        try:
                            # 1. Setup generative AI
                            llm = ChatGoogleGenerativeAI(
                                model="gemini-1.5-flash",
                                google_api_key=st.session_state.google_api_key,
                                temperature=0.1
                            )
                            
                            # 2. Build prompt template
                            qa_prompt = ChatPromptTemplate.from_messages([
                                ("system", st.session_state.custom_system_prompt),
                                ("human", "{input}"),
                            ])
                            
                            # 3. Retrieval RAG execution
                            retriever = vectorstore.as_retriever(search_kwargs={"k": 6})
                            question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
                            rag_chain = create_retrieval_chain(retriever, question_answer_chain)
                            
                            response = rag_chain.invoke({"input": query})
                            answer = response.get("answer", "")
                            
                            st.write(answer)
                            
                            # Cite files
                            sources = []
                            if "context" in response:
                                for doc in response["context"]:
                                    file_path = doc.metadata.get("file_path", "")
                                    if file_path and file_path not in sources:
                                        sources.append(file_path)
                                        
                            if sources:
                                st.markdown('<div class="sources-container"><b>Cited Files:</b><br>' + 
                                            "".join([f'<span class="source-tag">{src}</span>' for src in sources]) + 
                                            '</div>', unsafe_allow_html=True)
                                            
                            # Save back
                            chat_history.append({
                                "role": "assistant",
                                "content": answer,
                                "sources": sources
                            })
                            st.session_state.chat_histories[active_name] = chat_history
                            
                        except Exception as e:
                            st.error(f"Error querying model: {e}")
