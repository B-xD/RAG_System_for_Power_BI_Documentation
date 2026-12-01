# ingest.py

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from .config import settings

#Load our pdf file from the data directory 

def doc_splitter(pdf_path = settings.PDF_PATH, chunk_size = settings.CHUNK_SIZE , chunk_overlap = settings.CHUNK_OVERLAP):
    """ Load and split the document into chunks   """

    documents = PyPDFDirectoryLoader(pdf_path)
    
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        encoding_name = settings.ENCODING_NAME,
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP
    )

    chunks = documents.load_and_split(splitter)

    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f'\n --- chunk {i+1} --')
            print(f'producer:{chunk.metadata['producer']}')
            print(f'creator:{chunk.metadata['creator']}')
            print(f'creationdate:{chunk.metadata['creationdate']}')
            print(f'author:{chunk.metadata['author']}')
            print(f'title:{chunk.metadata['title']}')
            print(f'Source:{chunk.metadata['source']}')
            print(f'total_pages:{chunk.metadata['total_pages']}')
            print(f'page:{chunk.metadata['page']}')
            print(f'page_label:{chunk.metadata['page_label']}')
            print(f'Length: {len(chunk.page_content)} characters')
            print(f'content:')
            print(chunk.page_content)
            print('-'*40)

    return chunks


if __name__ == "__main__":
    chunks = doc_splitter()
    print(f"Loaded {len(chunks)} chunks from PDF")
