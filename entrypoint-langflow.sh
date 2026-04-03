#!/bin/bash
set -e

# Sécurité : On s'assure que Langflow peut écrire dans son propre répertoire de données
echo "🔧 Langflow : Fix des permissions et nettoyage des locks..."
chmod -R 777 /var/lib/langflow || true
rm -f /var/lib/langflow/*.lock /var/lib/langflow/*.journal || true

# Lancement de Langflow (commande originale de l'image)
# On utilise 'exec' pour que Langflow reçoive bien les signaux d'arrêt de Docker
echo "🚀 Démarrage de Langflow..."
exec langflow run --host 0.0.0.0 --port 7860
