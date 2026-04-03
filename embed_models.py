"""
embed_models.py — Source unique de vérité pour les modèles d'embedding.
========================================================================
Importé par :
  - ingest_opensearch.py  (création des index vectoriels)
  - Sites/core_app.py     (interface web Streamlit)

Ne pas dupliquer cette logique ailleurs !
"""

import requests

# ╔══════════════════════════════════════════════════════════════════╗
# ║  MODÈLES D'EMBEDDING SUPPLÉMENTAIRES                           ║
# ║                                                                 ║
# ║  Ajoutez ici les modèles d'embedding qui ne contiennent PAS     ║
# ║  le mot "embed" dans leur nom et ne seraient donc pas           ║
# ║  auto-détectés lors de la requête à Ollama.                     ║
# ║                                                                 ║
# ║  Format : "nom-ollama:tag" -> "suffixe-index"                  ║
# ║  Le suffixe est utilisé pour nommer l'index OpenSearch :        ║
# ║    ex: "le-petit-prince" + "-bge-m3" = "le-petit-prince-bge-m3"║
# ╚══════════════════════════════════════════════════════════════════╝
EXTRA_EMBED_MODELS = {
    "bge-m3:latest": "bge-m3",
    # "autre-model:tag": "suffixe",
}

# Modèle utilisé par défaut si Ollama est inaccessible
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text:v1.5"


def get_embed_short_name(model_name, extra_models=None):
    """
    Génère le suffixe court d'un modèle d'embedding, utilisé pour nommer les index.

    Exemples :
        nomic-embed-text:v1.5          → nomic
        mxbai-embed-large:latest       → mxbai
        snowflake-arctic-embed:latest  → snowflake-arctic
        bge-m3:latest                  → bge-m3   (via extra_models ou EXTRA_EMBED_MODELS)
    """
    if extra_models is None:
        extra_models = EXTRA_EMBED_MODELS
    # Priorité aux déclarations manuelles (évite les ambiguïtés)
    if model_name in extra_models:
        return extra_models[model_name]

    name = model_name.split(':')[0]  # Retire le tag (:latest, :v1.5…)
    for suffix in ['-embed-text', '-embed-large', '-arctic-embed', '-embed', '-text', '-large']:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
            break
    return name.lower().replace('_', '-')


def get_unique_embed_models(ollama_url, extra_models=None):
    """
    Interroge Ollama et retourne la liste des modèles d'embedding uniques (dédupliqués par digest).

    Combine deux sources :
      1. Détection automatique : tous les modèles dont le nom contient "embed".
      2. extra_models (ou EXTRA_EMBED_MODELS si None) : modèles déclarés manuellement.

    La déduplication par digest évite de créer deux index pour des modèles
    identiques (ex: nomic-embed-text:latest == nomic-embed-text:v1.5).
    """
    if extra_models is None:
        extra_models = EXTRA_EMBED_MODELS
    try:
        resp = requests.get(f"{ollama_url}/api/tags", timeout=10)
        if resp.status_code == 200:
            all_models = resp.json().get('models', [])
            all_model_names = {m['name'] for m in all_models}

            # 1. Auto-détection par nom
            embed_models = [m for m in all_models if 'embed' in m['name']]

            # 2. Ajout des modèles manuels s'ils sont installés dans Ollama
            for extra_name in extra_models:
                if extra_name in all_model_names:
                    extra_model = next(m for m in all_models if m['name'] == extra_name)
                    if extra_model not in embed_models:
                        embed_models.append(extra_model)

            # Déduplication par digest
            seen_digests = set()
            unique = []
            for m in embed_models:
                digest = m.get('digest', m['name'])
                if digest not in seen_digests:
                    seen_digests.add(digest)
                    unique.append(m['name'])

            return unique

    except Exception as e:
        print(f"  ⚠️  Impossible de contacter Ollama ({ollama_url}) : {e}")

    return [DEFAULT_EMBEDDING_MODEL]


def get_embed_model_map(ollama_url, extra_models=None):
    """
    Retourne un dict {short_name: full_model_name} pour tous les embeddings disponibles.
    Utilisé par l'interface web pour peupler le sélecteur et résoudre le nom complet.

    Paramètre extra_models : dict optionnel {model_name: short_name} pour les modèles
    sans "embed" dans leur nom. Si None, utilise EXTRA_EMBED_MODELS du module.

    Exemple de retour :
        {
            "nomic":            "nomic-embed-text:latest",
            "mxbai":            "mxbai-embed-large:latest",
            "snowflake-arctic": "snowflake-arctic-embed:latest",
            "bge-m3":           "bge-m3:latest",
        }
    """
    if extra_models is None:
        extra_models = EXTRA_EMBED_MODELS
    unique_models = get_unique_embed_models(ollama_url, extra_models)
    return {get_embed_short_name(m, extra_models): m for m in unique_models}
