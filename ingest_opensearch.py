import os
import sys
import json
import hashlib
import argparse
import requests
from pathlib import Path
from datetime import datetime
import time
import threading
from threading import Event

from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.pipeline_options import PdfPipelineOptions
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.vectorstores import OpenSearchVectorSearch

from embed_models import (
    DEFAULT_EMBEDDING_MODEL,
    get_embed_short_name,
    get_unique_embed_models,
)

# ────────────────────────────────────────────────────────────────────
#  Configuration fixe
# ────────────────────────────────────────────────────────────────────
# Récupération de la configuration depuis l'environnement (Single Source of Truth)
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OPENSEARCH_URL  = os.environ.get("OPENSEARCH_URL",  "http://localhost:9200")

# Dossier où les chunks parsés sont mis en cache (évite de relire les PDFs)
CACHE_DIR = Path(".docling_cache")


# ────────────────────────────────────────────────────────────────────
#  Utilitaires OpenSearch
# ────────────────────────────────────────────────────────────────────

def index_exists(opensearch_url, index_name):
    """Retourne True si l'index existe déjà sur OpenSearch."""
    try:
        r = requests.head(f"{opensearch_url}/{index_name}", timeout=5)
        return r.status_code == 200
    except Exception:
        return False


def delete_index(opensearch_url, index_name):
    """Supprime un index OpenSearch."""
    r = requests.delete(f"{opensearch_url}/{index_name}", timeout=10)
    if r.status_code in (200, 404):
        print(f"  🗑️  Index supprimé : {index_name}")
    else:
        print(f"  ⚠️  Impossible de supprimer {index_name} : {r.text}")


def get_index_doc_count(opensearch_url, index_name):
    """Retourne le nombre de documents indexés."""
    try:
        r = requests.get(f"{opensearch_url}/{index_name}/_count", timeout=5)
        return r.json().get("count", 0)
    except Exception:
        return 0


# ────────────────────────────────────────────────────────────────────
#  IDs déterministes (anti-doublon)
# ────────────────────────────────────────────────────────────────────

def make_chunk_id(source: str, chunk_index: int) -> str:
    """
    Génère un ID déterministe (sha256) à partir du nom de fichier source
    et de l'index du chunk dans ce fichier.

    Un même chunk re-envoyé à OpenSearch sera écrasé (Upsert) et non dupliqué.
    """
    raw = f"{source}::{chunk_index}"
    return hashlib.sha256(raw.encode()).hexdigest()[:32]


# ────────────────────────────────────────────────────────────────────
#  Cache de parsing Docling
# ────────────────────────────────────────────────────────────────────

def _cache_key(docs_dir: Path) -> str:
    """Clé de cache basée sur le chemin absolu du répertoire source."""
    return hashlib.sha256(str(docs_dir.resolve()).encode()).hexdigest()[:16]


def _cache_is_fresh(cache_file: Path, docs_dir: Path) -> bool:
    """
    Le cache est frais si aucun fichier source n'est plus récent que lui.
    """
    if not cache_file.exists():
        return False
    cache_mtime = cache_file.stat().st_mtime
    extensions = ["*.pdf", "*.docx", "*.html", "*.htm", "*.md", "*.txt"]
    for ext in extensions:
        for f in docs_dir.glob(ext):
            if f.stat().st_mtime > cache_mtime:
                return False  # Un fichier plus récent → cache périmé
    return True


def load_splits_from_cache(cache_file: Path):
    """Charge les chunks depuis le cache JSON."""
    with open(cache_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    splits = [
        Document(page_content=d["content"], metadata=d["metadata"])
        for d in data["chunks"]
    ]
    print(f"  📂 Cache chargé : {len(splits)} chunks depuis {cache_file.name}")
    print(f"     (Généré le {data['generated_at']} — source : {data['docs_dir']})")
    return splits


def save_splits_to_cache(cache_file: Path, splits, docs_dir: Path):
    """Sauvegarde les chunks dans le cache JSON."""
    CACHE_DIR.mkdir(exist_ok=True)
    data = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "docs_dir": str(docs_dir.resolve()),
        "chunks": [
            {"content": d.page_content, "metadata": d.metadata}
            for d in splits
        ]
    }
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"  💾 Cache sauvegardé : {cache_file.name} ({len(splits)} chunks)")


# ────────────────────────────────────────────────────────────────────
#  Indexation (avec batch adaptatif)
# ────────────────────────────────────────────────────────────────────

def _index_batch(batch, ids, embeddings, opensearch_url, index_name):
    """
    Indexe un lot. Retourne True si succès.
    Retourne False si une erreur survient (permet de déclencher le mode adaptatif).
    """
    try:
        OpenSearchVectorSearch.from_documents(
            batch,
            embeddings,
            opensearch_url=opensearch_url,
            http_compress=True,
            use_ssl=False,
            verify_certs=False,
            ssl_assert_hostname=False,
            ssl_show_warn=False,
            index_name=index_name,
            engine="lucene",
            bulk_size=10000,
            ids=ids,
        )
        return True
    except Exception as e:
        # On log l'erreur pour le debug mais on retourne False pour tenter de diviser le lot
        err_msg = str(e).lower()
        if "context length" not in err_msg and "nan" not in err_msg:
             print(f"\n      ⚠️ Note : Erreur détectée ({type(e).__name__}). Tentative de division du lot...")
        return False


def _index_adaptive(batch, ids, embeddings, opensearch_url, index_name, depth=0):
    """
    Tente d'indexer un lot. En cas d'erreur de contexte, coupe en deux récursivement.
    """
    indent = "      " + "  " * depth

    if _index_batch(batch, ids, embeddings, opensearch_url, index_name):
        return len(batch)

    if len(batch) == 1:
        print(f"\n{indent}⚠️  Chunk problématique isolé (NaN ou trop long).")
        print(f"{indent}   Id: {ids[0]}")
        print(f"{indent}   Action : Tentative de troncature à 500 car....", end=" ", flush=True)
        batch[0].page_content = batch[0].page_content[:500]
        if _index_batch(batch, ids, embeddings, opensearch_url, index_name):
            print("✓ (Tronqué)")
            return 1
        print("❌ Ignoré (Erreur persistante)")
        return 0

    mid = len(batch) // 2
    print(f"\n{indent}↘️  Lot trop gros ({len(batch)}), découpe en 2×{mid}...", flush=True)
    done = 0
    print(f"{indent}  Sous-lot A ({mid})...", end=" ", flush=True)
    done += _index_adaptive(batch[:mid], ids[:mid], embeddings, opensearch_url, index_name, depth + 1)
    print("✓" if done else "", flush=True)
    print(f"{indent}  Sous-lot B ({len(batch) - mid})...", end=" ", flush=True)
    done += _index_adaptive(batch[mid:], ids[mid:], embeddings, opensearch_url, index_name, depth + 1)
    print("✓", flush=True)
    return done


def ingest_for_model(splits, chunk_ids, index_name, embed_model,
                     ollama_url, opensearch_url, batch_size=50):
    """
    Indexe les chunks dans OpenSearch avec IDs déterministes (Upsert safe).
    """
    total = len(splits)
    print(f"\n  ▶ Embedding : {embed_model}")
    print(f"  ▶ Index cible : {index_name}")
    print(f"  ▶ {total} chunks (lots de {batch_size}, adaptatif + IDs déterministes)")

    embeddings = OllamaEmbeddings(base_url=ollama_url, model=embed_model)
    indexed = 0
    consecutive_failures = 0

    for i in range(0, total, batch_size):
        batch       = splits[i:i + batch_size]
        batch_ids   = chunk_ids[i:i + batch_size]
        batch_num   = (i // batch_size) + 1
        total_batchs = (total + batch_size - 1) // batch_size
        print(f"    📦 Lot {batch_num}/{total_batchs} ({len(batch)} chunks)...", end=" ", flush=True)

        try:
            done = _index_adaptive(batch, batch_ids, embeddings, opensearch_url, index_name)
            indexed += done
            
            if done == 0 and len(batch) > 0:
                consecutive_failures += 1
            else:
                consecutive_failures = 0

            if done == len(batch):
                print("✓")
            
            # Si on a trop d'échecs consécutifs, on arrête le massacre
            if consecutive_failures >= 3:
                print(f"\n  ❌ ÉCHEC CRITIQUE : Trop d'erreurs consécutives. Connexion perdue ?")
                break

        except Exception as e:
            print(f"❌ Erreur Fatale : {e}")
            break

    if indexed == total:
        print(f"  ✅ Succès : {index_name} ({indexed}/{total} chunks upsertés)")
    elif indexed > 0:
        print(f"  ⚠️  Succès Partiel : {index_name} ({indexed}/{total} chunks upsertés, {total-indexed} échecs)")
    else:
        print(f"  ❌ ÉCHEC GLOBAL : Aucun chunk n'a pu être indexé pour {index_name}.")


# ────────────────────────────────────────────────────────────────────
#  Main
# ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Ingestion intelligente de documents dans OpenSearch",
        epilog="""
Exemples :
  # Crée/met à jour un index par modèle d'embedding (mode recommandé)
  python ingest_opensearch.py ritz-hotel --dir ./docs/ritz --multi-embed

  # Ajoute uniquement l'index bge-m3 sans toucher aux existants
  python ingest_opensearch.py ritz-hotel --dir ./docs/ritz --embed-model bge-m3:latest

  # Force la reconstruction complète de tous les index (wipe + rebuild)
  python ingest_opensearch.py ritz-hotel --dir ./docs/ritz --multi-embed --force

  # Ignore le cache Docling et reparse les PDFs
  python ingest_opensearch.py ritz-hotel --dir ./docs/ritz --multi-embed --no-cache

  # Activer l'OCR pour les documents scannés (Lourd en RAM !)
  python ingest_opensearch.py scanner-index --dir ./docs/scans --ocr
        """
    )
    parser.add_argument("index", help="Nom de base de l'index (ex: ritz-hotel)")
    parser.add_argument("--dir", default="./docs", help="Répertoire des documents source")
    parser.add_argument("--multi-embed", action="store_true",
                        help="Un index par modèle d'embedding détecté dans Ollama")
    parser.add_argument("--embed-model", default=None,
                        help="Modèle d'embedding spécifique (ignoré si --multi-embed)")
    parser.add_argument("--force", action="store_true",
                        help="Supprime et recrée les index existants (Wipe & Rebuild)")
    parser.add_argument("--no-cache", action="store_true",
                        help="Ignore le cache Docling et reparse les PDFs depuis zéro")
    parser.add_argument("--ocr", action="store_true",
                        help="Active l'OCR (RapidOCR) pour les PDFs (très gourmand en RAM)")
    args = parser.parse_args()

    BASE_INDEX = args.index
    DOCS_DIR   = Path(args.dir)

    print(f"\n{'='*60}")
    print(f"  Index de base  : {BASE_INDEX}")
    print(f"  Source docs    : {DOCS_DIR}")
    if args.multi_embed:
        print(f"  Mode           : Multi-embed")
    elif args.embed_model:
        print(f"  Mode           : Embed unique ({args.embed_model})")
    else:
        print(f"  Mode           : Legacy ({DEFAULT_EMBEDDING_MODEL})")
    if args.force:
        print(f"  ⚠️  --force     : Les index existants seront supprimés et recréés")
    if args.no_cache:
        print(f"  ⚠️  --no-cache  : Reparse complet des PDFs (cache ignoré)")
    print(f"{'='*60}\n")

    # ── Parsing Docling (avec cache) ──────────────────────────────────
    if not DOCS_DIR.exists():
        print(f"❌ Erreur : Le dossier '{DOCS_DIR}' n'existe pas.")
        return

    cache_file = CACHE_DIR / f"{BASE_INDEX}_{_cache_key(DOCS_DIR)}.json"

    if not args.no_cache and _cache_is_fresh(cache_file, DOCS_DIR):
        print("📋 Parsing Docling ignoré : cache à jour.")
        splits = load_splits_from_cache(cache_file)
    else:
        extensions = ["*.pdf", "*.docx", "*.html", "*.htm", "*.md", "*.txt"]
        files = []
        for ext in extensions:
            files.extend(DOCS_DIR.glob(ext))

        if not files:
            print(f"❌ Aucun fichier valide trouvé dans '{DOCS_DIR}'")
            return

        print(f"📄 {len(files)} fichier(s) à parser avec Docling...\n")
        
        # Configuration de Docling (OCR à la demande)
        pipeline_options = PdfPipelineOptions()
        pipeline_options.do_ocr = args.ocr
        if args.ocr:
            print("  🔍 OCR activé (RapidOCR). Préparez votre RAM !")
        else:
            print("  ⚡ OCR désactivé (parsing natif uniquement)")
            print("    (Pour activer OCR, utiliser le flag --ocr dans la commande).")
            
        print("\n  🧠 Phase 1 : Initialisation de l'IA (Docling)")
        print("     → Chargement des modèles de structure...")
        start_init = time.time()
        converter = DocumentConverter(
            format_options={
                "pdf": PdfFormatOption(pipeline_options=pipeline_options)
            }
        )
        print(f"     ✅ Modèles chargés ({time.time() - start_init:.1f}s)")
        
        all_documents = []
        total_files = len(files)
        
        print("\n  🧠 Phase 2 : Analyse des documents")
        
        def heartbeat_logger(stop_evt, f_idx, tot, f_name, s_time):
            """Envoie un signe de vie toutes les 20s pendant le parsing lourd."""
            while not stop_evt.is_set():
                stop_evt.wait(20)
                if stop_evt.is_set(): break
                curr_elapsed = time.time() - s_time
                print(f"  [{f_idx}/{tot}]   ... analyse toujours en cours ({curr_elapsed:.0f}s)...", flush=True)

        for i, file_path in enumerate(files):
            file_idx = i + 1
            print(f"  [{file_idx}/{total_files}] Analyse layout : {file_path.name}...")
            
            start_time = time.time()
            stop_event = Event()
            heartbeat_thread = threading.Thread(
                target=heartbeat_logger, 
                args=(stop_event, file_idx, total_files, file_path.name, start_time)
            )
            
            try:
                heartbeat_thread.start()
                # On lance la conversion Docling (bloquant)
                result = converter.convert(str(file_path))
                stop_event.set() # On arrête le heartbeat
                heartbeat_thread.join()
                
                md_content = result.document.export_to_markdown()
                elapsed = time.time() - start_time
                print(f"  [{file_idx}/{total_files}] ✅ Fini en {elapsed:.1f}s")
                
                all_documents.append(Document(
                    page_content=md_content,
                    metadata={"source": file_path.name}
                ))
            except Exception as e:
                stop_event.set()
                if heartbeat_thread.is_alive(): heartbeat_thread.join()
                print(f"  [{file_idx}/{total_files}] ❌ Erreur : {e}")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000, chunk_overlap=200, add_start_index=True
        )
        splits = text_splitter.split_documents(all_documents)
        print(f"\n✂️  {len(splits)} chunks générés.")

        # Enrichissement des métadonnées
        for i, chunk in enumerate(splits):
            source   = chunk.metadata.get('source', 'Inconnu')
            chunk_id = i + 1
            prefix   = f"[Source: {source}, Chunk {chunk_id}/{len(splits)}]\n"
            chunk.page_content = prefix + chunk.page_content
            chunk.metadata['chunk_id'] = chunk_id

        if not args.no_cache:
            save_splits_to_cache(cache_file, splits, DOCS_DIR)

    # ── IDs déterministes ─────────────────────────────────────────────
    chunk_ids = [
        make_chunk_id(
            chunk.metadata.get('source', 'unknown'),
            chunk.metadata.get('chunk_id', i)
        )
        for i, chunk in enumerate(splits)
    ]

    # ── Sélection des modèles ─────────────────────────────────────────
    if args.multi_embed:
        embed_models = get_unique_embed_models(OLLAMA_BASE_URL)
        print(f"\n🔍 {len(embed_models)} modèle(s) d'embedding détecté(s) :")
        for m in embed_models:
            print(f"   - {m}  →  suffixe: -{get_embed_short_name(m)}")
    elif args.embed_model:
        embed_models = [args.embed_model]
    else:
        embed_models = None  # Mode legacy

    # ── Indexation ────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  INDEXATION DANS OPENSEARCH")
    print(f"{'='*60}")

    if embed_models is None:
        # Mode legacy : index sans suffixe
        if args.force and index_exists(OPENSEARCH_URL, BASE_INDEX):
            delete_index(OPENSEARCH_URL, BASE_INDEX)
        ingest_for_model(splits, chunk_ids, BASE_INDEX,
                         DEFAULT_EMBEDDING_MODEL, OLLAMA_BASE_URL, OPENSEARCH_URL)
        nb_created = 1
    else:
        nb_created  = 0
        nb_skipped  = 0
        nb_rebuilt  = 0

        for embed_model in embed_models:
            short_name   = get_embed_short_name(embed_model)
            target_index = f"{BASE_INDEX}-{short_name}"
            exists       = index_exists(OPENSEARCH_URL, target_index)

            if exists and not args.force:
                doc_count = get_index_doc_count(OPENSEARCH_URL, target_index)
                print(f"\n  ℹ️  Index existant : {target_index} ({doc_count} docs)")
                print(f"     → Upsert : nouveaux chunks ajoutés, existants mis à jour.")
            elif exists and args.force:
                print(f"\n  ♻️  --force : reconstruction de {target_index}")
                delete_index(OPENSEARCH_URL, target_index)
                nb_rebuilt += 1
            else:
                print(f"\n  🆕 Nouvel index : {target_index}")

            ingest_for_model(splits, chunk_ids, target_index,
                             embed_model, OLLAMA_BASE_URL, OPENSEARCH_URL)
            nb_created += 1

        summary = f"{nb_created} index traité(s)"
        if nb_rebuilt:
            summary += f", dont {nb_rebuilt} reconstruits (--force)"
    print(f"\n🎉 Ingestion terminée ! {nb_created} index traité(s).")
    if cache_file.exists():
        print(f"   💡 Cache Docling disponible : {cache_file}")
        print(f"      Prochain run plus rapide (skip parsing). Utilisez --no-cache pour forcer.")


if __name__ == "__main__":
    main()
