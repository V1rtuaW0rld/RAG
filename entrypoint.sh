#!/bin/bash
set -e

# Determine the site to run (defaults to master)
SITE_TO_RUN=${SITE:-master}

# Ensure we are in the app directory
cd /app

# Sécurité : On s'assure que les bases de données SQLite sont accessibles en écriture par Docker
echo "🔧 Setting database permissions..."
find /app/Sites -name "*.db" -exec chmod 666 {} + 2>/dev/null || true

# Ensure site folder exists
if [ ! -d "/app/Sites/$SITE_TO_RUN" ]; then
    echo "ERROR: Site folder /app/Sites/$SITE_TO_RUN not found."
    exit 1
fi

# Run the Streamlit app
# We fix the internal port to 8501, and we map it to the desired host port in docker-compose
echo "🚀 Starting RAG Site: $SITE_TO_RUN..."
streamlit run "/app/Sites/$SITE_TO_RUN/app.py" --server.port 8501 --server.address 0.0.0.0
