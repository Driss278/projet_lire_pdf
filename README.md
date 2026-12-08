# RAG-777

Application Streamlit pour interroger des fichiers PDF avec LangChain, Chroma et Ollama en local.

## Démarrage sous Windows / PowerShell

Depuis la racine du projet :

```powershell
uv sync
ollama pull nomic-embed-text
ollama pull llama3.2
uv run streamlit run app.py
```

Ollama doit être installé et lancé. L’application utilise par défaut son API locale à `http://localhost:11434`. Dans la barre latérale, vous pouvez changer l’adresse ainsi que les modèles d’embeddings et de chat.

Dans l’application, ajoutez vos PDF, cliquez **Indexer les PDF**, puis posez vos questions dans la zone de chat. Les vecteurs sont stockés dans `store/`, dans la collection `rag777_ollama`. Cette collection dédiée évite de mélanger les embeddings Ollama avec ceux de l’ancienne base Chroma.

Les paramètres `OLLAMA_BASE_URL` peuvent aussi être fournis dans l’environnement. Exemple PowerShell :

```powershell
$env:OLLAMA_BASE_URL = "http://localhost:11434"
```
"# projet_lire_pdf" 
