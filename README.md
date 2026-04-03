# 🐳 RAG Industrialisé - Modèle Multi-Site

Ce dépôt est un modèle prêt à l'emploi pour déployer un écosystème de RAG (Retrieval-Augmented Generation) multi-site utilisant Docker, Langflow, OpenSearch et Ollama.

## 🏗️ Architecture

- **OpenSearch** : Base de données vectorielle pour le stockage des documents.
- **Langflow** : Orchestrateur visuel pour les flux RAG.
- **Streamlit** : Interface utilisateur personnalisable pour chaque site.
- **Docker Compose** : Gestion centralisée des services et des variables d'environnement.

## 🚀 Démarrage Rapide

Ce template est **"Batteries Included"** (Clé en main). Il est déjà pré-configuré pour fonctionner avec les réglages par défaut.

1. **Lancement des services** :
   ```bash
   docker compose build
   docker compose up -d
   ```

2. **Accès aux interfaces** :
   - **Master Admin** : http://localhost:8500
   - **Exemple Le Petit Prince** : http://localhost:8501
   - **Langflow** : http://localhost:7860

## 📂 Structure du Projet

- `Sites/` : Contient la logique d'application (`core_app.py`) et les sous-dossiers par site avec leur `config.json`.
- `docs/` : Répertoire où déposer vos documents PDF/Markdown pour l'ingestion.
- `ingest_opensearch.py` : Script pour indexer vos documents dans OpenSearch.

## 🔧 Personnalisation : Créer un nouveau site

Pour ajouter un nouveau site RAG à cette architecture, suivez ces étapes :

### 🧠 Côté Langflow
1. **Dupliquer le flux** : Dans l'interface Langflow (port 7860), dupliquez un flux existant (ex: le modèle LePetitPrince).
2. **Récupérer l'ID** : Notez le nouvel ID du flux (visible dans l'URL du navigateur).
3. **Ollama** : Vérifiez que l'adresse Ollama est correcte pour votre environnement.
4. **OpenSearch** : Dans le composant OpenSearch, définissez le nom de votre nouvel index (ex: `mon-nouveau-site`).
5. **Prompt** : Adaptez le "Prompt Template" selon les spécificités de votre nouveau sujet.

### 📂 Côté Fichiers & Docker
6. **Arborescence** : Dupliquez le dossier d'un site existant pour créer le vôtre :
   ```bash
   cd ./Sites
   cp -R lpp newsite
   ```
   Éditez ensuite `newsite/config.json` pour y mettre le nouvel **ID Flow** et votre nom d'index.
7. **Docker Compose** : Copiez/collez la section `rag-lpp` dans le fichier `docker-compose.yml`. Remplacez toutes les occurrences de `lpp` par le nom de votre nouveau site.
8. **Ports** : Choisissez un port disponible sur votre hôte (ex: `8502:8501`) pour exposer votre nouveau site.

---
*Ce projet est fourni à titre de modèle pédagogique pour l'industrialisation de systèmes RAG.*
