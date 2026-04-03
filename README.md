# 🐳 RAG Industrialisé - Modèle Multi-Site

Ce dépôt est un modèle prêt à l'emploi pour déployer un écosystème de RAG (Retrieval-Augmented Generation) multi-site utilisant Docker, Langflow, OpenSearch et Ollama.

## 🏗️ Architecture

- **OpenSearch** : Base de données vectorielle pour le stockage des documents.
- **Langflow** : Orchestrateur visuel pour les flux RAG.
- **Streamlit** : Interface utilisateur personnalisable pour chaque site.
- **Docker Compose** : Gestion centralisée des services et des variables d'environnement.

## 🚀 Démarrage Rapide

1. **Configuration initiale** :
   - Copiez `docker-compose.yml` et le dossier `Sites/`.
   - Modifiez le bloc `x-common-env` dans `docker-compose.yml` avec votre clé API Langflow et l'URL de votre serveur Ollama.

2. **Lancement des services** :
   ```bash
   docker compose up -d
   ```

3. **Accès aux interfaces** :
   - **Master Admin** : http://localhost:8500
   - **Exemple Le Petit Prince** : http://localhost:8501
   - **Langflow** : http://localhost:7860

## 📂 Structure du Projet

- `Sites/` : Contient la logique d'application (`core_app.py`) et les sous-dossiers par site avec leur `config.json`.
- `docs/` : Répertoire où déposer vos documents PDF/Markdown pour l'ingestion.
- `ingest_opensearch.py` : Script pour indexer vos documents dans OpenSearch.

## 🔧 Personnalisation

Pour ajouter un nouveau site :
1. Créez un sous-dossier dans `Sites/` avec un `config.json`.
2. Ajoutez le service correspondant dans le `docker-compose.yml` en utilisant l'ancre `<<: *common-env`.
3. Indexez vos documents avec `python ingest_opensearch.py [nom_du_site]`.

---
*Ce projet est fourni à titre de modèle pédagogique pour l'industrialisation de systèmes RAG.*
