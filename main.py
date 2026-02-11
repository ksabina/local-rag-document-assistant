import glob
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader, PyPDFLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings




# Load ALL text 
txt_files = glob.glob("data/*.txt")
documents = []

for file_path in txt_files:
    loader = TextLoader(file_path)
    documents.extend(loader.load())



# Load ALL PDF files
pdf_files = glob.glob("data/*.pdf")

for file_path in pdf_files:
    loader = PyPDFLoader(file_path)
    documents.extend(loader.load())


#Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500, 
    chunk_overlap=150
    )
docs = text_splitter.split_documents(documents)


# Create embeddings and Chroma vector store
embeddings = OllamaEmbeddings(model="llama3")  
vector_store = Chroma.from_documents(docs, embeddings)



# Updated template with separate context and history

template = """
Answer the question based on the context provided and conversation history.

Context from documents:
{document_context}

Conversation History:
{conversation_history}

Question: {question}

Answer:
 
"""

#Initialize Ollama LLM
model = OllamaLLM(model="llama3")
prompt = ChatPromptTemplate.from_template(template)
chain = prompt | model



def handle_conversation(vector_store):
    conversation_history = "" 
    print("Welcome to the AI Chatbot! Type 'exit' to quit.")

    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            print("Goodbye!")
            break


        # Retrieve relevant documents
        relevant_docs = vector_store.similarity_search(user_input, k=3)
        document_context = "\n".join([doc.page_content for doc in relevant_docs])

        # Build prompt 
        final_prompt = prompt.format_prompt(
            document_context=document_context,
            conversation_history=conversation_history,
            question=user_input
            )

        # Generate answer
        answer = model.invoke(final_prompt)
        print("Chatbot:", answer)
        
        #Update conversation history
        conversation_history += f"\nUser: {user_input}\nAI: {answer}"


if __name__ == "__main__":
    handle_conversation(vector_store)
    



