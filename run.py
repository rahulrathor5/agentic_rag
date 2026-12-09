# from app.core.config import get_settings

# setting=get_settings()

# print(f"app name:{setting.groq_model}")
# print(f"app environments:{setting.groq_api_key }")


from app.servies.ingestion import load_file,chunk_documents
from pathlib import Path
from app.rag.vectorstore import add_documents
from app.core.config import Settings




# docs=load_file(Path("E:/lang/agentic_rag/data/sample_kb/company_it_handbook.md"))

# docs=chunk_documents(docs)

# add_documents(docs)



# print(len(docs))

import uvicorn

if __name__=="__main__":
    uvicorn.run("app.main:app",host="127.0.0.1",port=8000,reload=True)