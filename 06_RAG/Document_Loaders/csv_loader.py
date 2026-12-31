from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path='Social_Network_ads.csv')

docs = loader.load()

# 1. Number of documents
print("Total Documents:", len(docs))

# 2. Type of docs
print("Docs type:", type(docs))

# 3. Type of first document
print("First document type:", type(docs[0]))

# 4. First document content
print("First document content:")
print(docs[0].page_content)

# 5. First document metadata
print("First document metadata:")
print(docs[0].metadata)

# 6. Second document content
print("Second document content:")
print(docs[1].page_content)