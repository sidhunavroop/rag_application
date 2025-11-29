import wget
from langchain_ollama import ChatOllama
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# 1. LLM
llm = ChatOllama(model="llama3.2", temperature=0.7)

# 2. Load & split documents
filename = "companyPolicies.txt"
url = "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/6JDbUb_L3egv_eOkouY71A.txt"
wget.download(url, out=filename)

loader = TextLoader(filename)
documents = loader.load()
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
docs = text_splitter.split_documents(documents)

# 3. Embeddings & vector store
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vectorstore = Chroma.from_documents(docs, embeddings)
retriever = vectorstore.as_retriever()

# 4. Prompt template & document‑combination chain
system_prompt = "Use the given context to answer the question. If you don't know the answer, say you don't know. Context: {context}"
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])
combine_chain = create_stuff_documents_chain(llm=llm, prompt=prompt)

# 5. Create retrieval chain
qa_chain = create_retrieval_chain(retriever=retriever, combine_docs_chain=combine_chain)

# 6. Query
response = qa_chain.invoke({"input": "Can I eat in company vehicles?"})
print(response.get('answer') or response.get('result') or response.get('text'))

