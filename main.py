from dotenv import load_dotenv
from langchain_text_splitters import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

load_dotenv()

with open("StateOfTheUnion.txt", encoding="utf8") as f:
    state_of_the_union = f.read()

text_splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len
)

texts = text_splitter.create_documents([state_of_the_union])

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")

vector_store = Chroma(
    collection_name="test_collection",
    embedding_function=embeddings
)

ids = vector_store.add_documents(texts)

results = vector_store.similarity_search(
    'Who invaded Ukraine?',
    k=2
)

for res in results:
    print(f"* {res.page_content} [{res.metadata}]\n\n")