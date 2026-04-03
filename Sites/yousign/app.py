import sys
import os

# Ajout du dossier parent au sys.path pour trouver core_app.py
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core_app import run_app

if __name__ == "__main__":
    run_app()
