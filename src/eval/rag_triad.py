
from openai import OpenAI

from deepeval import evaluate
from deepeval.test_case import LLMTestCase
from deepeval.dataset import EvaluationDataset
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualRelevancyMetric
from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric
from deepeval.evaluate import DisplayConfig

from ..retriever import get_retriever
from ..config import settings

from .. import prompts 

client = OpenAI(
        api_key = settings.OPENAI_API_KEY,
        base_url = settings.BASE_URL
    )

retriever = get_retriever()

def _retriever(user_query:str, retriever = retriever):

    try:
        relevant_chunks = retriever.invoke(user_query)
        return [d.page_content for d in relevant_chunks]

    except Exception as e:
        print(f"retrieval failed, error {e}")
        return []


def generate_answers(user_query: str,
                     context_list: list[str],
                     client = client,
                     model_name = settings.CHAT_MODEL,
                     system_prompt = prompts.SYSTEM_PROMPT, 
                     user_prompt = prompts.USER_PROMPT_TEMPLATE

        
):
    context_for_query = chr(10).join(context_list)

    prompt = [
        {'role' : 'developer', 'content': system_prompt},
        {'role': 'user', 'content': user_prompt.format(
            context = context_list,
            question = user_query

        )}
    ]

    try: 
        response = client.chat.completions.create(
            model = model_name, 
            messages = prompt,
            temperature= 1
    )
        generate = response.choices[0].message.content

    except Exception as e:
        generate = f" Sorry, I encountered the following error: {e}"

    return generate 

#define the eval metrics 
def eval(user_query: str, golden_answers: str = None):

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

    _retrieve = _retriever(user_query)
    for i, doc in enumerate(_retrieve, 1):
         print(f'Document {i} \n{doc} \n')

    answer = generate_answers(user_query, _retrieve)
    print(f"Generated response: \n {answer} \n")
    
    if golden_answers == None:
        test_case = LLMTestCase(
        input = user_query,
        actual_output= answer,
        retrieval_context=_retrieve 
    ) 
    else: 
        test_case = LLMTestCase(
                input = user_query,
                actual_output= answer,
                retrieval_context=_retrieve,
                expected_output = golden_answers,
            ) 
          
    try:
        #Evaluate the RAG system using the evaluate function
        evaluation = evaluate(
        test_cases = [test_case],
        metrics = [faithfulness, contextual_relevancy, answer_relevancy],
        display_config=DisplayConfig(results_folder="./outputs/evaluation_logs") #save the results in a file 
    ) 
        
    except Exception as e:
        evaluation = f"evaluation failed because of this error {e}"

    return evaluation
    
if __name__ == "__main__":

    print("\n RAG TRIAD WITHOUT GROUND ANSWERS !!! \n")
    user_queries = ["How can I import data from an Excel file into Power BI Desktop?",
                 "What is the difference between power BI Desktop for windows and Power BI?",
                 'Can Power BI use AI to to analyze my data?'
                 ]
    user_query = "How do I create relationships between tables?"

    for query in user_queries:
        evaluate = eval(user_query)
        evaluate

    # print("\n RAG TRIAD WITH GROUND ANSWERS !!! \n")
    # user_queries = ["How can I import data from an Excel file into Power BI Desktop?",
    #             "What is the difference between power BI Desktop for windows and Power BI?",
    #             'Can Power BI use AI to to analyze my data?'
    #             ]

    # #We manually collected some answers from the documentation
    # ground_answers = ["""To import data from an Excel file into Power BI Desktop, follow these steps:
    # 1. Open Power BI Desktop.
    # 2. On the Home ribbon, select Get Data.
    # 3. Choose Excel from the list of data sources and click Connect.
    # 4. Browse to the Excel file and select Open.
    # 5. In the Navigator window, select the worksheet(s) or table(s) you want to import.
    # 6. Click Load to import the data directly, or Transform Data to clean and shape the data in Power Query Editor before loading it.
    # Power BI imports Excel tables efficiently and preserves relationships, column names, and data types when possible.""",
    # """
    # Power BI Desktop is a Windows application running on your PC,  whereas Power BI is a cloud service that you use through the web browser.
    #                 """,
    #                 """
    # yes, Power BI can use artificial intelligence to analyze your data, searching for some useful or interesting patterns.
    #                 """
    #                 ]
    # for user_query, gound_answer in zip(user_queries, ground_answers):
    #     _evaluation = eval(user_query, gound_answer)
    #     _evaluation

    #python3 -m src.eval.rag_triad
    