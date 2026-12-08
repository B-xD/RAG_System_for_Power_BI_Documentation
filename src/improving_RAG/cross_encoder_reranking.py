
from deepeval.dataset import EvaluationDataset
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualRelevancyMetric
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.evaluate import DisplayConfig


from sentence_transformers import SentenceTransformer
from sentence_transformers.cross_encoder import CrossEncoder
from rank_bm25 import BM25Okapi
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from deepeval import evaluate
from deepeval.test_case import LLMTestCase
import json 
import numpy as np

from ..eval.rag_triad import generate_answers, eval, _retriever
from src.retriever import get_retriever
from ..config import settings
from .reranking import eval_after_reranking 


user_query = "How do I create relationships between tables?"

retrieve_ = get_retriever()
chunks = retrieve_.invoke(user_query)
docs = []
for i, doc in enumerate(chunks, 1):
     docs.append(doc.page_content)

encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')


reranked = encoder.rank(user_query, docs)
#reranked = encoder.rank(user_query,[c for c in docs], top_k = 4)

ranked_docs = []
for rank in reranked:
    print(f"{rank['score']:.2f}\t{docs[rank['corpus_id']]}")
    ranked_docs.append(docs[rank['corpus_id']])

eval = eval_after_reranking(ranked_docs, user_query)
eval 

# scored_documents = zip(docs[reranked['score']], docs)
# print(scored_documents)

#pair the query and the document together 
# pairs = []
# for query, doc in zip(user_query, docs):
#      pairs.append((query, doc))

# scores = encoder.predict(pairs)

# scored_docs = zip(scores, docs)
# reranked_docs = sorted(scored_docs, reverse=True)
# print(reranked_docs)


#  if __name__ == "__main__":
#      user_query = "How do I create relationships between tables?"
    
#      top_docs = bm25_reranking(user_query)
#      print(top_docs)
#      run_eval = eval_after_reranking(top_docs, user_query)
#      run_eval

# from langchain_community.document_loaders import TextLoader
# from langchain_community.vectorstores import FAISS
# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_text_splitters import RecursiveCharacterTextSplitter

# from langchain_classic.retrievers.contextual_compression import ContextualCompressionRetriever
# from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
# from langchain_community.cross_encoders import HuggingFaceCrossEncoder

# cross_encoder = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-v2-m3")
# reranker_ = CrossEncoderReranker(model=cross_encoder, top_n=3)

# compression_retriever = ContextualCompressionRetriever(
#     base_compressor=reranker_,
#     base_retriever=docs,
# )

# compressed_docs = compression_retriever.invoke(user_query)
# for i, doc in enumerate(compressed_docs, 1):
#     print(f"Document {i}:\n{doc}\n")

#python3 -m src.improving_RAG.cross_encoder_reranking