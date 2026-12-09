from pathlib import Path
from app.core.config import get_settings
from app.servies.ingestion import load_file,chunk_documents
from app.rag.vectorstore import add_documents

setting=get_settings()

folder=Path(setting.sample_kb_dir)

files=[p for p in folder.iterdir() if p.is_file()]

all_docs=[]

for path in files:
    all_docs.extend(load_file(path))

chunks=chunk_documents(all_docs)
ids=add_documents(chunks)
print(f"indexed {len(files)} files->{len(chunks)} chunks->{len(ids)} pinecone vectors")

   


