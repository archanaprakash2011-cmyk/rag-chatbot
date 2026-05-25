
# Resume RAG Chatbot
Ask questions about any resume in plain English and get accurate, document-grounded answers — no hallucinations, no guessing. Built using LangChain, ChromaDB, and OpenAI.
## What problem does this solve?
Standard AI chatbots answer from general training data and can hallucinate facts. This chatbot grounds every answer in the actual resume document. If the information isn't there, it says so.
Example questions you can ask:

"What AI experience does this person have?"
"What companies have they worked at?"
"What certifications do they hold?"

## How it works
my_data.txt → docs.py (chunks the text) → vectorstore.py (embeds + stores in ChromaDB) → rag.py (retrieves top 3 chunks, builds prompt) → chatbot.py (interactive CLI)
## Tech stack
ComponentToolLLMGPT-4o-mini (OpenAI)EmbeddingsOpenAI EmbeddingsVector storeChromaDB (local)ChunkingLangChain RecursiveCharacterTextSplitterFrameworkLangChain
## How to run

Clone the repo and cd into it
Install: pip install langchain langchain-openai langchain-community langchain-text-splitters chromadb
Save your resume as plain text in a file called my_data.txt
Set your key: export OPENAI_API_KEY=your_key_here
Build the vector store: python vectorstore.py
Start chatting: python chatbot.py — type "quit" to exit

## Built by
Archana Prakash — AI Customer Success & Prompt Engineering Leader with 15+ years in enterprise program management.
LinkedIn: https://linkedin.com/in/archanaprakash
