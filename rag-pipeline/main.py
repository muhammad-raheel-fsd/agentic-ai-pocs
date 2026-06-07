import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

# Load environment variables from the .env file
load_dotenv()

print("Loading PDF document...")
loader = PyPDFLoader("TechCorp_Official_Employee_Handbook.pdf")
documents = loader.load()

print(
    "<=================================Documents loaded successfully. Here are the contents =========================================>"
)
for doc in documents:
    print(doc.page_content)

print(
    "<=================================Splitting document into chunks =============================================>"
)
print("Chunking text...")
text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = text_splitter.split_documents(documents)

for chunk in chunks:
    print(
        f"Chunk =====================================> {chunks.index(chunk) + 1}/{len(chunks)}"
    )
    print(chunk.page_content)


print("Creating vector database...")
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vector_db = Chroma.from_documents(
    documents=chunks, embedding=embeddings, persist_directory="./chroma_db"
)

print("Vector database created successfully.", embeddings, vector_db)

# Configure the database to act as a document retriever
retriever = vector_db.as_retriever(search_kwargs={"k": 2})

# Define the hidden prompt structure for the LLM
template = """
Use the following pieces of retrieved context to answer the question. 
If you don't know the answer, just say that you don't know. 
Use three sentences maximum and keep the answer concise. You can respond to greetings, but if the question is not related to the employee handbook, please politely decline to answer.

Context: {context}

Question: {question}

Answer:
"""
prompt = PromptTemplate.from_template(template)


# Initialize the free Gemini model tier
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.7,
    api_key=os.getenv("GOOGLE_API_KEY"),
)


# Helper function to stitch retrieved chunks into a single text block
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


# Connect everything together using LangChain Expression Language (LCEL)
rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
)

print("\n=== Chat Active (Type ':q' to exit) ===\n")

while True:
    # 1. Capture dynamic user input
    user_question = input("Ask a question about the employee handbook: ").strip()

    # 2. Check for the exit command condition
    if user_question.lower() == ":q":
        print("Exiting chat session. Goodbye!")
        break

    # 3. Skip processing if the user just pressed Enter without typing
    if not user_question:
        continue

    # 4. Invoke the chain using the required dict format
    response = rag_chain.invoke(user_question)

    # 5. Extract and print the answer string from the output payload
    print(f"Answer: {response.content}\n")
