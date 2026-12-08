# src/retriever.py
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from .config import settings


def get_retriever():
    embeddings = OpenAIEmbeddings(
        api_key = settings.OPENAI_API_KEY,
        base_url = settings.BASE_URL,
        model=settings.EMBEDDING_MODEL)

    vectordb = Chroma(
        embedding_function=embeddings,
        persist_directory=settings.VECTOR_DB_DIR,
        collection_metadata = {'hnsw:space': 'cosine'},
        collection_name = 'powerBI_collection',
       
    )

    retriever = vectordb.as_retriever(
        search_type="similarity",
        search_kwargs={"k": settings.TOP_K}
    )

    return retriever

if __name__ == "__main__":
    user_query = 'How to access the power query editor in Power BI?'
    retrieve = get_retriever()
    results = retrieve.invoke(user_query)
    docs = []
    for i, doc in enumerate(results, 1):
        print(f'Document {i} \n{doc.page_content} \n')
        docs.append(doc.page_content)
    print(docs)
    