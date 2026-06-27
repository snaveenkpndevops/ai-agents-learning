from langchain_text_splitters import RecursiveCharacterTextSplitter

text = """
Terraform is an Infrastructure as Code tool.

Terraform allows provisioning cloud resources.

Terraform State stores infrastructure metadata.

Terraform Modules improve reusability.
"""

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_text(text)

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}")
    print(chunk)