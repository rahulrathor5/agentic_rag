from pathlib import Path

#current working directory

root=Path("./agentic_rag")

#folders to create

folders=[
    "app/api",
    "app/core",
    "app/rag",
    "app/servies",
    "data",
    "template",
    "static",
    "uploads",
    "tests",
]

#file to create

files=[
    "app/main.py",
    "ingest_sample_kb.py",
    "run.py",
    ".gitignore",
]


#create folder

for folder in folders:
    (root/folder).mkdir(parents=True,exist_ok=True)

#create files

for file in files:
    (root/file).touch(exist_ok=True)

print("project structure created successfully")