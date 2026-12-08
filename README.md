# RAG-777

Application Streamlit pour interroger des fichiers PDF avec LangChain, Chroma et Ollama en local.
## Notebook Jupyter

Le notebook [`Untitled-1.ipynb`](Untitled-1.ipynb) présente un exemple de RAG appliqué au rapport financier annuel 2023 de l’OCP. Il charge et découpe un PDF, indexe ses passages dans Chroma avec les embeddings Ollama, puis utilise `llama3.2` pour répondre aux questions. Il contient également une étape d’évaluation de l’ancrage des réponses dans le contexte fourni.

Le chemin du PDF dans le notebook est actuellement configuré pour un fichier local. Modifiez la variable `pdf_file` pour indiquer l’emplacement de votre propre document avant d’exécuter les cellules.



Ollama doit être installé et lancé. L’application utilise par défaut son API locale à `http://localhost:11434`. Dans la barre latérale, vous pouvez changer l’adresse ainsi que les modèles d’embeddings et de chat.

Dans l’application, ajoutez vos PDF, cliquez **Indexer les PDF**, puis posez vos questions dans la zone de chat. Les vecteurs sont stockés dans `store/`, dans la collection `rag777_ollama`. Cette collection dédiée évite de mélanger les embeddings Ollama avec ceux de l’ancienne base Chroma.

Les paramètres `OLLAMA_BASE_URL` peuvent aussi être fournis dans l’environnement. Exemple PowerShell :


"# projet_lire_pdf" 
