import streamlit as st
import streamlit.components.v1 as components
import requests
import uuid
import re
import json
import sqlite3
import os
import subprocess
import time
import sys
from pathlib import Path
from datetime import datetime

# Ajout du dossier parent au sys.path pour importer embed_models
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

from embed_models import get_embed_short_name

def run_app():
    # --- Chargement de la configuration ---
    # On cherche le config.json dans le dossier du script qui appelle (le dossier du site)
    # Streamlit définit __file__ comme étant le script principal lancé
    import __main__
    base_dir = os.path.dirname(os.path.abspath(__main__.__file__))
    CONFIG_FILE = os.path.join(base_dir, "config.json")
    
    if not os.path.exists(CONFIG_FILE):
        st.error(f"Fichier '{CONFIG_FILE}' introuvable.")
        st.stop()
        
    with open(CONFIG_FILE, "r", encoding="utf-8") as f:
        config = json.load(f)

    # --- Configuration de la page ---
    st.set_page_config(
        page_title=config.get("page_title", config.get("project_name", "RAG")), 
        page_icon=config.get("page_icon", "🔍"), 
        layout="wide"
    )

    # ── Sidebar Droite : injection JS (fonctionne après rendu DOM) ──────────
    # Le CSS st.markdown() est appliqué avant le rendu → ignoré par Streamlit.
    # components.html() crée un iframe dont le JS peut accéder à window.parent.document
    # et manipuler directement les éléments après qu'ils soient dans le DOM.
    components.html("""
    <script>
    (function() {
        var W = '29vw'; // Largeur du panneau Sources

        function applyLayout() {
            var doc = window.parent.document;
            var main = doc.querySelector('section[data-testid="stMain"]');
            if (!main) return;

            var blocks = main.querySelectorAll('div[data-testid="stHorizontalBlock"]');
            blocks.forEach(function(block) {
                // :scope > garantit les enfants directs uniquement
                var cols = block.querySelectorAll(':scope > div[data-testid="stColumn"]');
                if (cols.length !== 2) return;

                var chat = cols[0], src = cols[1];

                // Récupère la couleur de fond réelle de la page
                var bg = window.parent.getComputedStyle(doc.body).backgroundColor;

                // Panneau sources : fixé à droite, scroll indépendant
                src.style.setProperty('position', 'fixed', 'important');
                src.style.setProperty('top', '2.0rem', 'important');
                src.style.setProperty('right', '0', 'important');
                src.style.setProperty('width', W, 'important');
                src.style.setProperty('height', 'calc(100vh - 2.0rem)', 'important');
                src.style.setProperty('overflow-y', 'auto', 'important');
                src.style.setProperty('overflow-x', 'hidden', 'important');
                src.style.setProperty('box-shadow', '-1px 0 0 0 rgba(255,255,255,0.15)', 'important');
                src.style.setProperty('padding', '1.5rem 1rem 2rem 1.5rem', 'important');
                src.style.setProperty('z-index', '900', 'important');
                src.style.setProperty('background-color', bg || '#0e1117', 'important');

                // Zone chat : compense la largeur du panneau fixe
                chat.style.setProperty('margin-right', 'calc(' + W + ' + 1rem)', 'important');
                chat.style.setProperty('flex', '1 1 0%', 'important');
                chat.style.removeProperty('width');
            });
        }

        // Relance avec debounce pour éviter les tempêtes d'événements
        var debounce;
        function scheduleApply() {
            clearTimeout(debounce);
            debounce = setTimeout(applyLayout, 80);
        }

        // Tentatives initiales (le DOM peut ne pas être prêt immédiatement)
        var tries = 0;
        var init = setInterval(function() {
            applyLayout();
            if (++tries >= 30) clearInterval(init); // ~7.5s
        }, 250);

        // Observe les reruns Streamlit (modifications du body)
        new MutationObserver(scheduleApply).observe(
            window.parent.document.body,
            { childList: true, subtree: true }
        );
    })();
    </script>
    """, height=0, scrolling=False)

    # --- Affectation des variables ---
    # On s'assure que le chemin de la BDD est relatif au dossier du site
    db_val = config.get("db_path", "chat_history.db")
    if not os.path.isabs(db_val):
        DB_PATH = os.path.join(base_dir, db_val)
    else:
        DB_PATH = db_val
        
    # Identifiants des composants Langflow (Valeurs par défaut du Master Flow)
    LLM_COMPONENT_ID = config.get("llm_component_id", "LanguageModelComponent-zPIgf")
    OPENSEARCH_COMPONENT_ID = config.get("opensearch_component_id", "OpenSearchVectorStoreComponent-M4APr")
    EMBEDDING_COMPONENT_ID = config.get("embedding_component_id", "OllamaEmbeddings-Lkaxv")

    # --- Mode Docker & Réseau (Single Source of Truth) ---
    IN_DOCKER       = os.environ.get("RUNNING_IN_DOCKER") == "1"
    OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", config.get("ollama_base_url", "http://localhost:11434"))
    OPENSEARCH_URL  = os.environ.get("OPENSEARCH_URL",  config.get("opensearch_url",  "http://localhost:9200"))
    
    API_URL = config["api_url"]
    API_KEY = os.environ.get("LANGFLOW_API_KEY", config.get("api_key"))
    
    # Adaptation automatique des URLs internes si on est dans Docker
    if IN_DOCKER:
        # Pour Langflow API, on redirige vers le nom de service interne du réseau Docker
        if "localhost" in API_URL:
            API_URL = API_URL.replace("localhost", "langflow:7860")
        if "127.0.0.1" in API_URL:
            API_URL = API_URL.replace("127.0.0.1", "langflow:7860")
        if "rag.virtuaworld.org" in API_URL:
            # On force le passage par l'URL interne HTTP (plus sûr en inter-conteneur)
            API_URL = API_URL.replace("https://rag.virtuaworld.org", "http://langflow:7860")
            
    LOADING_MSG = config.get("loading_message", "Recherche en cours...")

    # Mode : Site Dédié ou Master Admin
    FIXED_INDEX = config.get("index_name") # Si présent, c'est un site dédié

    # Chemins racines
    # PROJECT_ROOT déjà défini plus haut pour l'import
    DOCS_ROOT = os.path.join(PROJECT_ROOT, 'docs')
    INGEST_SCRIPT = os.path.join(PROJECT_ROOT, 'ingest_opensearch.py')

    # --- Helpers ---
    def get_opensearch_indices():
        try:
            response = requests.get(f"{OPENSEARCH_URL}/_cat/indices?format=json", timeout=5)
            if response.status_code == 200:
                indices_data = response.json()
                return [idx['index'] for idx in indices_data if not idx['index'].startswith('.')]
        except Exception:
            pass
        return ["lpp", "yousign", "alfresco", "ritz"]

    def discover_sites():
        """Scanne Sites/ pour trouver les sites dédiés avec un config.json valide.
        Retourne un dict {nom_dossier: config_dict}."""
        sites_dir = os.path.dirname(os.path.abspath(__file__))
        found = {}
        for entry in sorted(os.listdir(sites_dir)):
            entry_path = os.path.join(sites_dir, entry)
            if not os.path.isdir(entry_path):
                continue
            if entry in ('master', '__pycache__', '.streamlit'):
                continue
            cfg_path = os.path.join(entry_path, 'config.json')
            if os.path.exists(cfg_path):
                try:
                    with open(cfg_path, 'r', encoding='utf-8') as f:
                        found[entry] = json.load(f)
                except Exception:
                    pass
        return found

    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  FILTRAGE DES MODÈLES LLM — Ajoutez ici les modèles à exclure ║
    # ╚══════════════════════════════════════════════════════════════════╝
    MAX_LLM_SIZE_GB = 18.0
    EXCLUDED_LLM_MODELS = [
        "qwen3-coder-next:q4_K_M",
        "glm-4.7-flash:latest",
        "bge-m3:latest",
        "voytas26/openclaw-oss-20b-deterministic:latest",
        # Ajoutez d'autres noms ici...
    ]

    from embed_models import get_unique_embed_models

    def get_ollama_models(type="llm"):
        try:
            if type == "embed":
                return get_unique_embed_models(OLLAMA_BASE_URL)
            
            response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
            if response.status_code == 200:
                models_data = response.json()
                # Filtre LLM : exclure embeddings, modèles trop lourds et liste noire
                valid = []
                for m in models_data.get('models', []):
                    name = m['name']
                    size_gb = m.get('size', 0) / (1024**3)
                    if 'embed' in name.lower(): continue
                    if name in EXCLUDED_LLM_MODELS: continue
                    if size_gb > MAX_LLM_SIZE_GB: continue
                    valid.append(name)
                return valid or ["qwen2.5:14b"]
        except Exception:
            pass
        return ["qwen2.5:14b"] if type == "llm" else ["nomic-embed-text:v1.5"]

    # --- Base de données ---
    def init_db():
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute('''CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, sources TEXT, model_used TEXT, embedding_used TEXT, index_used TEXT)''')
        c.execute('''CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, name TEXT, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)''')
        # Migrations silencieuses
        for col in ["model_used", "embedding_used", "index_used"]:
            try: c.execute(f"ALTER TABLE messages ADD COLUMN {col} TEXT")
            except: pass
        conn.commit()
        conn.close()

    def get_all_sessions():
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT session_id, name FROM sessions ORDER BY updated_at DESC")
        rows = c.fetchall()
        conn.close()
        return [{"session_id": r[0], "name": r[1]} for r in rows]

    def load_history(session_id):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT role, content, sources, model_used, embedding_used, index_used FROM messages WHERE session_id=? ORDER BY id ASC", (session_id,))
        rows = c.fetchall()
        conn.close()
        messages = []
        for role, content, sources_json, model, embed, idx_used in rows:
            msg = {"role": role, "content": content, "model": model, "embedding": embed, "index": idx_used}
            if sources_json: msg["sources"] = json.loads(sources_json)
            messages.append(msg)
        return messages

    def save_message(session_id, role, content, sources=None, model=None, embedding=None, index_used=None):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        if role == "user":
            c.execute("SELECT name FROM sessions WHERE session_id=?", (session_id,))
            if not c.fetchone():
                title = content[:30] + "..." if len(content) > 30 else content
                c.execute("INSERT INTO sessions (session_id, name) VALUES (?, ?)", (session_id, title))
            else:
                c.execute("UPDATE sessions SET updated_at=CURRENT_TIMESTAMP WHERE session_id=?", (session_id,))
        sources_json = json.dumps(sources) if sources else None
        c.execute("INSERT INTO messages (session_id, role, content, sources, model_used, embedding_used, index_used) VALUES (?, ?, ?, ?, ?, ?, ?)",
                  (session_id, role, content, sources_json, model, embedding, index_used))
        conn.commit()
        conn.close()

    def delete_session(session_id):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
        c.execute("DELETE FROM sessions WHERE session_id=?", (session_id,))
        conn.commit()
        conn.close()

    # --- Sources ---
    def fetch_chunk_from_opensearch(chunk_id, target_index):
        try:
            query = {"query": {"term": {"metadata.chunk_id": int(chunk_id)}}, "size": 1}
            response = requests.post(f"{OPENSEARCH_URL}/{target_index}/_search", json=query)
            if response.status_code == 200:
                hits = response.json().get('hits', {}).get('hits', [])
                if hits: return hits[0].get('_source', {}).get('text', 'Texte introuvable.')
        except: pass
        return f"Contenu indisponible pour le chunk {chunk_id}."

    def extract_sources_from_text(text, target_index):
        sources = []
        pattern = r'(?:Chunk|R\u00e9f\u00e9rence\s*:)\s+(\d+)(?:/\d+)?'
        matches = re.finditer(pattern, text, re.IGNORECASE)
        seen = set()
        for m in matches:
            cid = m.group(1)
            if cid not in seen:
                seen.add(cid)
                sources.append({"content": fetch_chunk_from_opensearch(cid, target_index), "file_path": f"Chunk {cid}"})
        return sources

    # --- Helpers Admin ---
    def get_docs_path(radical):
        """Retourne le chemin du dossier docs pour un radical donné."""
        return os.path.join(DOCS_ROOT, radical)

    def list_docs(radical):
        """Liste les fichiers dans le dossier docs d'un projet."""
        docs_path = get_docs_path(radical)
        if not os.path.isdir(docs_path):
            return []
        files = []
        for f in sorted(Path(docs_path).iterdir()):
            if f.is_file() and not f.name.startswith('.'):
                size_mb = f.stat().st_size / (1024 * 1024)
                files.append({
                    'name': f.name,
                    'size_mb': round(size_mb, 2),
                    'path': str(f),
                    'suffix': f.suffix.lower()
                })
        return files

    def get_index_radical(index_name):
        """Extrait le radical d'un nom d'index (ex: 'lpp-nomic' -> 'lpp')."""
        # On cherche le plus long préfixe qui correspond à un dossier docs/
        if os.path.isdir(get_docs_path(index_name)):
            return index_name
        # Sinon on découpe par le dernier tiret
        parts = index_name.rsplit('-', 1)
        if len(parts) == 2 and os.path.isdir(get_docs_path(parts[0])):
            return parts[0]
        # Récursif pour des radicaux composés (ex: alfresco-index)
        if '-' in index_name:
            candidate = index_name.rsplit('-', 1)[0]
            result = get_index_radical(candidate)
            if result:
                return result
        return index_name  # Fallback : le nom tel quel

    # --- Initialisation ---
    init_db()
    if "session_id" not in st.session_state: st.session_state.session_id = str(uuid.uuid4())
    if "messages" not in st.session_state: st.session_state.messages = load_history(st.session_state.session_id)
    if "view_sources_idx" not in st.session_state: st.session_state.view_sources_idx = None
    if "admin_mode" not in st.session_state: st.session_state.admin_mode = False
    if "ingestion_running" not in st.session_state: st.session_state.ingestion_running = False
    if "ingestion_log" not in st.session_state: st.session_state.ingestion_log = ""

    # --- Sidebar ---
    with st.sidebar:
        st.title(config.get("project_name", "Assistant RAG"))
        
        st.header("⚙\ufe0f Param\u00e8tres")
        
        # Mode Master : Sélecteur de Sites (routeur)
        if not FIXED_INDEX:
            available_sites = discover_sites()
            site_names = list(available_sites.keys())
            if site_names:
                # Afficher les noms de projets dans le sélecteur
                site_labels = {k: v.get('project_name', k) for k, v in available_sites.items()}
                selected_site_key = st.selectbox(
                    "🌐 Sélectionner le site",
                    site_names,
                    format_func=lambda x: f"{available_sites[x].get('page_icon', '📁')} {site_labels[x]}"
                )
                # Charger dynamiquement la config du site sélectionné
                routed_config = available_sites[selected_site_key]
                API_URL = routed_config['api_url']
                API_KEY = routed_config.get('api_key', API_KEY)
                LOADING_MSG = routed_config.get('loading_message', LOADING_MSG)
                LLM_COMPONENT_ID = routed_config.get('llm_component_id', LLM_COMPONENT_ID)
                OPENSEARCH_COMPONENT_ID = routed_config.get('opensearch_component_id', OPENSEARCH_COMPONENT_ID)
                EMBEDDING_COMPONENT_ID = routed_config.get('embedding_component_id', EMBEDDING_COMPONENT_ID)
                selected_index = routed_config.get('index_name', selected_site_key)
                # On marque qu'on est en mode routé (pour le calcul d'index)
                FIXED_INDEX = selected_index
                st.info(f"📂 Site : **{site_labels[selected_site_key]}** · Index : `{selected_index}`")
            else:
                st.warning("Aucun site trouvé dans Sites/")
                selected_index = "lpp"
        else:
            selected_index = FIXED_INDEX
            st.info(f"📂 Index : {selected_index}")

        # Modèles
        llm_models = get_ollama_models("llm")
        selected_model = st.selectbox("Modèle LLM", llm_models)
        embed_models = get_ollama_models("embed")
        selected_embed = st.selectbox("Modèle d'Embedding", embed_models)
        
        st.divider()

        # Boutons principaux
        bc1, bc2 = st.columns(2)
        with bc1:
            if st.button("➕ Nouvelle discussion", use_container_width=True):
                st.session_state.session_id = str(uuid.uuid4())
                st.session_state.messages = []
                st.session_state.view_sources_idx = None
                st.session_state.admin_mode = False
                st.rerun()
        with bc2:
            admin_label = "💬 Chat" if st.session_state.admin_mode else "📂 Documents"
            if st.button(admin_label, use_container_width=True):
                st.session_state.admin_mode = not st.session_state.admin_mode
                st.rerun()

        st.subheader("📜 Historique")
        sessions = get_all_sessions()
        for s in sessions:
            c1, c2 = st.columns([4, 1])
            with c1:
                if st.button(f"💬 {s['name']}", key=f"s_{s['session_id']}", type="primary" if s["session_id"] == st.session_state.session_id else "secondary", use_container_width=True):
                    st.session_state.session_id = s["session_id"]
                    st.session_state.messages = load_history(s["session_id"])
                    st.session_state.view_sources_idx = None
                    st.session_state.admin_mode = False
                    st.rerun()
            with c2:
                if st.button("🗑️", key=f"d_{s['session_id']}"):
                    delete_session(s["session_id"])
                    if st.session_state.session_id == s["session_id"]:
                        st.session_state.session_id = str(uuid.uuid4()); st.session_state.messages = []
                    st.rerun()

    # --- Déterminer le radical du projet ---
    radical = get_index_radical(selected_index)

    # --- Main UI ---
    col1, col2 = st.columns([2, 1], gap="large")

    with col1:
        # Affichage du titre du projet (support emojis)
        # En mode Master routé, on utilise le titre du site sélectionné
        if 'routed_config' in dir():
            page_title = routed_config.get("page_title", routed_config.get("project_name", "RAG"))
        else:
            page_title = config.get("page_title", config.get("project_name", "RAG"))
        st.markdown(f"## {page_title}")
        if st.session_state.admin_mode:
            # ╔══════════════════════════════════════════════════════════════╗
            # ║  CONSOLE D'ADMINISTRATION DOCUMENTAIRE                     ║
            # ╚══════════════════════════════════════════════════════════════╝
            st.subheader("📂 Gestion Documentaire")
            docs_path = get_docs_path(radical)

            # --- Info projet ---
            st.info(f"📁 Projet : **{radical}**  ·  Dossier : `docs/{radical}/`")

            # --- Listing des fichiers ---
            st.markdown("#### 📋 Documents actuels")
            docs = list_docs(radical)
            if not docs:
                st.warning(f"Aucun document dans `docs/{radical}/`. Ajoutez des fichiers ci-dessous.")
            else:
                # Tableau des fichiers avec bouton de suppression
                for i, doc in enumerate(docs):
                    fcol1, fcol2, fcol3 = st.columns([5, 2, 1])
                    with fcol1:
                        icon = {'.pdf': '📕', '.md': '📝', '.txt': '📄', '.docx': '📘'}.get(doc['suffix'], '📎')
                        st.markdown(f"{icon} **{doc['name']}**")
                    with fcol2:
                        st.caption(f"{doc['size_mb']} Mo")
                    with fcol3:
                        if st.button("🗑️", key=f"del_doc_{i}"):
                            try:
                                os.remove(doc['path'])
                                st.success(f"Supprimé : {doc['name']}")
                                time.sleep(0.5)
                                st.rerun()
                            except Exception as e:
                                st.error(f"Erreur : {e}")
                st.caption(f"**{len(docs)}** fichier(s) · {sum(d['size_mb'] for d in docs):.1f} Mo au total")

            st.divider()

            # --- Upload ---
            st.markdown("#### ⬆️ Téléverser des documents")
            uploaded_files = st.file_uploader(
                "Glissez-déposez vos fichiers ici",
                type=['pdf', 'md', 'txt', 'docx', 'html', 'csv', 'json'],
                accept_multiple_files=True,
                key="doc_uploader"
            )
            if uploaded_files:
                # On évite la boucle infinie de rerun en vérifiant si on a déjà traité ces fichiers
                current_upload_hash = str([f.name + str(f.size) for f in uploaded_files])
                if st.session_state.get("last_upload_hash") != current_upload_hash:
                    os.makedirs(docs_path, exist_ok=True)
                    for uf in uploaded_files:
                        dest = os.path.join(docs_path, uf.name)
                        with open(dest, 'wb') as f:
                            f.write(uf.getbuffer())
                    st.session_state["last_upload_hash"] = current_upload_hash
                    st.success(f"✅ {len(uploaded_files)} fichier(s) téléversé(s) dans `docs/{radical}/` - Prêt pour l'indexation !")
                    time.sleep(1)
                    st.rerun()

            st.divider()

            # --- Réindexation ---
            st.markdown("#### 🚀 Réindexation")
            
            rebuild_mode = st.checkbox("🔄 Reconstruire l'index de zéro (Purge OpenSearch)", value=False, help="Si décoché, le système fera un ajout incrémental (plus rapide).")
            
            force_flag = "--force" if rebuild_mode else ""
            st.caption(f"Commande : `python ingest_opensearch.py {radical} --dir ./docs/{radical} --multi-embed {force_flag}`")

            # Etat 1 : En attente
            if not st.session_state.ingestion_running and not st.session_state.ingestion_log:
                r_col1, r_col2 = st.columns(2)
                with r_col1:
                    if st.button("🚀 Lancer l'indexation", use_container_width=True, type="primary"):
                        if not docs:
                            st.error("Aucun document a indexer.")
                        else:
                            st.session_state.ingestion_running = True
                            st.session_state.ingestion_log = ""
                            st.rerun()
                with r_col2:
                    if st.button("Rafraichir", use_container_width=True):
                        st.rerun()

            # Etat 2 : Lancement & streaming live
            elif st.session_state.ingestion_running:
                st.warning("Indexation en cours... Veuillez patienter.")
                log_placeholder = st.empty()
                log_placeholder.code("Demarrage du processus...", language="text")
                try:
                    # Dans Docker, on utilise le python système, pas de .venv
                    python_exe = "python" if IN_DOCKER else os.path.join(PROJECT_ROOT, '.venv', 'bin', 'python')
                    
                    cmd = [
                        python_exe,
                        INGEST_SCRIPT,
                        radical,
                        '--dir', f'./docs/{radical}',
                        '--multi-embed'
                    ]
                    if rebuild_mode:
                        cmd.append("--force")

                    # On force le mode non-bufférisé pour un streaming instantané
                    env = os.environ.copy()
                    env["PYTHONUNBUFFERED"] = "1"

                    process = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding='utf-8',
                        errors='replace',
                        cwd=PROJECT_ROOT,
                        bufsize=1,
                        env=env
                    )
                    full_log = ""
                    for line in iter(process.stdout.readline, ''):
                        full_log += line
                        log_placeholder.code(full_log[-4000:], language="text")
                    process.stdout.close()
                    process.wait()
                    st.session_state.ingestion_log = full_log
                    st.session_state.ingestion_running = False
                    st.rerun()
                except Exception as e:
                    st.session_state.ingestion_running = False
                    st.session_state.ingestion_log = f"ERREUR : {e}"
                    st.rerun()

            # Etat 3 : Resultat final affiche
            else:
                log = st.session_state.ingestion_log
                if "ERREUR" in log or "Traceback" in log:
                    st.error("Reindexation echouee - voir le log ci-dessous.")
                else:
                    st.success("Reindexation terminee avec succes !")
                st.code(log[-4000:], language="text")
                st.divider()
                if st.button("Nouvelle reindexation", use_container_width=True):
                    st.session_state.ingestion_log = ""
                    st.session_state.ingestion_running = False
                    st.rerun()




        else:
            # ╔══════════════════════════════════════════════════════════════╗
            # ║  INTERFACE CHAT (Mode normal)                              ║
            # ╚══════════════════════════════════════════════════════════════╝
            st.subheader("Discussion")
            for idx, m in enumerate(st.session_state.messages):
                with st.chat_message(m["role"]):
                    if m["role"] == "assistant":
                        st.caption(f"🔧 LLM: {m.get('model')} | 🧠 Embed: {m.get('embedding')} | 📂 Index: {m.get('index')}")
                    st.markdown(m["content"])
                    if m["role"] == "assistant" and m.get("sources"):
                        if st.button("📚 Revoir les sources", key=f"b_{idx}"):
                            st.session_state.view_sources_idx = idx; st.rerun()

            if prompt := st.chat_input("Posez votre question..."):
                st.chat_message("user").markdown(prompt)
                st.session_state.messages.append({"role": "user", "content": prompt, "model": selected_model, "embedding": selected_embed, "index": selected_index})
                save_message(st.session_state.session_id, "user", prompt, model=selected_model, embedding=selected_embed, index_used=selected_index)
                st.session_state.view_sources_idx = len(st.session_state.messages)

                # Détermination de l'index REEL à utiliser
                # Si mode dédié : radical + suffixe du modèle
                # Si mode master : selected_index est déjà le nom complet
                if FIXED_INDEX:
                    suffix = get_embed_short_name(selected_embed)
                    actual_index_to_use = f"{selected_index}-{suffix}"
                else:
                    actual_index_to_use = selected_index

                # Tweaks API (utilise les IDs du site routé ou dédié)
                tweaks = {}
                actual_llm_id = LLM_COMPONENT_ID
                actual_os_id = OPENSEARCH_COMPONENT_ID
                actual_emb_id = EMBEDDING_COMPONENT_ID

                if actual_os_id:
                    tweaks[actual_os_id] = {"index_name": actual_index_to_use}
                if actual_llm_id:
                    tweaks[actual_llm_id] = {
                        "model": [{
                            "name": selected_model, "provider": "Ollama",
                            "metadata": {"model_class": "ChatOllama", "model_name_param": "model", "api_key_param": "api_key", "base_url_param": "base_url"}
                        }],
                        "base_url": OLLAMA_BASE_URL
                    }
                if actual_emb_id:
                    tweaks[actual_emb_id] = {"model_name": selected_embed, "base_url": OLLAMA_BASE_URL}

                payload = {"output_type": "chat", "input_type": "chat", "input_value": prompt, "session_id": st.session_state.session_id, "tweaks": tweaks}

                with st.chat_message("assistant"):
                    st.caption(f"🔧 {selected_model} | 🧠 {selected_embed} | 📂 {selected_index}")
                    with st.spinner(LOADING_MSG):
                        try:
                            # Diagnostic de clé API pour le debug
                            if not API_KEY or API_KEY == "votre_cle_api_ici":
                                st.error("🔑 Clé API Langflow manquante ou non configurée dans le docker-compose.yml (x-common-env).")
                                st.stop()

                            # Diagnostic de clé API pour le debug
                            if not API_KEY or API_KEY == "votre_cle_api_ici":
                                st.error("🔑 Clé API Langflow manquante ou non configurée dans le docker-compose.yml (x-common-env).")
                                st.stop()
                            headers = {"x-api-key": API_KEY}
                            resp = requests.post(API_URL, json=payload, headers=headers)
                            resp.raise_for_status()
                            data = resp.json()
                            
                            # Lecture sécurisée de la réponse Langflow
                            outputs = data.get("outputs", [])
                            if not outputs:
                                st.error("Le Flow Langflow n'a retourné aucun résultat (outputs vide). Vérifiez vos nœuds dans l'interface Langflow.")
                                st.stop()
                                
                            inner_outputs = outputs[0].get("outputs", [])
                            if not inner_outputs:
                                st.error("Le Flow a démarré mais n'a produit aucune sortie. Vérifiez si un modèle ou une base de données est déconnecté.")
                                st.stop()
                                
                            res_obj = inner_outputs[0].get("results", {})
                            ans = res_obj.get("message", {}).get("text", "")
                            
                            if not ans:
                                st.warning("L'IA a retourné une réponse vide.")
                            
                            srcs = extract_sources_from_text(ans, actual_index_to_use)
                            st.markdown(ans)
                            st.session_state.messages.append({"role": "assistant", "content": ans, "sources": srcs, "model": selected_model, "embedding": selected_embed, "index": selected_index})
                            save_message(st.session_state.session_id, "assistant", ans, srcs, model=selected_model, embedding=selected_embed, index_used=selected_index)
                            st.rerun()
                        except Exception as e:
                            st.error(f"Erreur API : {e}")

    with col2:
        st.subheader("📑 Sources")
        srcs_to_show = []
        if st.session_state.view_sources_idx is not None and st.session_state.view_sources_idx < len(st.session_state.messages):
            m = st.session_state.messages[st.session_state.view_sources_idx]
            if "sources" in m:
                srcs_to_show = m["sources"]
                st.info(f"Sources : {m.get('model')} / {m.get('index')}")
        elif len(st.session_state.messages) > 0:
            for m in reversed(st.session_state.messages):
                if m["role"] == "assistant":
                    srcs_to_show = m.get("sources", []); break
        
        if not srcs_to_show: st.write("Les sources s'afficheront ici.")
        else:
            for i, s in enumerate(srcs_to_show):
                with st.expander(f"📁 {s.get('file_path', f'Source {i+1}')}", expanded=True):
                    content = s.get('content', '')
                    # Auto-correction si le contenu est 'indisponible' (lié au problème de suffixe)
                    if "indisponible" in content.lower():
                        try:
                            # Re-calcul de l'index complet pour ce message précis
                            radical = m.get('index', selected_index)
                            embed = m.get('embedding', selected_embed)
                            if radical and embed:
                                suffix = get_embed_short_name(embed)
                                full_idx = radical if radical.endswith(suffix) else f"{radical}-{suffix}"
                                # Extraction du numéro de chunk (depuis "Chunk 62")
                                cid_match = re.search(r'(\d+)', s.get('file_path', ''))
                                if cid_match:
                                    new_content = fetch_chunk_from_opensearch(cid_match.group(1), full_idx)
                                    if "indisponible" not in new_content.lower():
                                        content = new_content
                        except: pass
                    st.markdown(f"_{content}_")
