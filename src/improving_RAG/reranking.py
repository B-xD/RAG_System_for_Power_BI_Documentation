"""
Answer Relevancy is still low, while Faithfulness and Contextual Precision  are still high,
this means that the generation side of the RAG system is fine. 
However, our retrieval side needs improvement.

In this file, we will perform chunk reranking to try and improve the quality of our retrieval
"""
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
from ..prompts import SYSTEM_PROMPT, USER_PROMPT_TEMPLATE

llm = ChatOpenAI(
    api_key=settings.OPENAI_API_KEY,
    base_url=settings.BASE_URL,
    model=settings.CHAT_MODEL,
    temperature=0.4
)

def bm25_reranking(user_query:str, number_of_docs:int = 5):
    
    retrieve_ = get_retriever()
    chunks = retrieve_.invoke(user_query)
    docs = []
    for i, doc in enumerate(chunks, 1):
        docs.append(doc.page_content)

    #tokenize docs and query
    tokenized_documents = [doc.split() for doc in docs]
    tokenized_query = user_query.split()

    bm25 = BM25Okapi(tokenized_documents)
    doc_scores = bm25.get_scores(tokenized_query)

    #this code is another way of getting the documents sorted by score 
    sorted_indices = np.argsort(doc_scores)[::-1]
    # reranked_docs_bm25 = [(docs[i], float(doc_scores[i])) for i in sorted_indices]
    sorted_documents = [docs[i] for i in sorted_indices]
    sorted_score = [float(doc_scores[i]) for i in sorted_indices]

    score_per_doc = {}
    for doc, score in zip(sorted_documents, sorted_score):
        score_per_doc.update({float(score): doc}) 

    #save rerank results in json 
    with open('./outputs/reranking/bm25.json', 'w', encoding='utf-8') as f:
        json.dump(score_per_doc, f, ensure_ascii=False, indent=4)

    top_docs = bm25.get_top_n(tokenized_query, docs, n=number_of_docs)

    return top_docs

#run the eval 
def eval_after_reranking(
        top_docs,
        user_query: str,
        golden_answers: str = None
):

    #set up metrics 
    faithfulness = FaithfulnessMetric(
            threshold=0.7,
            model = 'gpt-4o',
            include_reason = True
        )
    
    contextual_relevancy = ContextualRelevancyMetric(
            threshold=0.7,
            model = 'gpt-4o',
            include_reason = True
        )
    
    answer_relevancy = AnswerRelevancyMetric(
            threshold=0.7,
            model = 'gpt-4o',
            include_reason = True
        )

    
    #top_docs = bm25_reranking()
    _retrieve = top_docs
    answer = generate_answers(user_query, _retrieve)
    #print(f"Generated answer: \n {answer}")

    if golden_answers == None:
        test_case = LLMTestCase(
            input = user_query,
            actual_output = answer,
            retrieval_context=_retrieve
        )

    else:
        test_case = LLMTestCase(
                    input = user_query,
                    expected_output= golden_answers ,
                    actual_output = answer,
                    retrieval_context=_retrieve
                )

    try:
        evaluation = evaluate(
            test_cases = [test_case],
            metrics = [faithfulness, contextual_relevancy, answer_relevancy],
            display_config=DisplayConfig(results_folder="./outputs/evaluation_logs/after_reranking") #save the results in a file 
        )

    except Exception as e:
        evaluation = f"Sorry, the following error was encountered {e}"

    return evaluation 

if __name__ == "__main__":
    user_query = "How do I create relationships between tables?"
    
    top_docs = bm25_reranking(user_query)
    print(top_docs)
    run_eval = eval_after_reranking(top_docs, user_query)
    run_eval
#python3 -m src.improving_RAG.reranking
