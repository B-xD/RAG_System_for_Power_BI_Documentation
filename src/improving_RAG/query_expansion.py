"""
In the rag evaluation we had a low Contextual Relevancy score. 
The low score might be due to a buggy or poor retrival. 
The retrieved documents are not relevant enough to for the LLm to use them to answer queries.
To try and improve that score, we are going to use query expansion to improve the retrieval, 
"""

from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from ..config import settings
from ..eval.rag_triad import generate_answers, eval 

llm = ChatOpenAI(
    api_key=settings.OPENAI_API_KEY,
    base_url=settings.BASE_URL,
    model=settings.CHAT_MODEL,
    temperature=0.4
)

#query expantion 
query_expansion_system_message = """
You are a power BI documentation expert who helps answer queries about how to use Power BI.
Perform query expansion on the question below. If there are multiple common ways of phrasing a user question \
or common synonyms for key words in the question, make sure to return multiple versions \
of the query with the different phrasings.

If there are acronyms or words you are not familiar with, do not try to rephrase them.

Return at least 3 versions of the question as a list.
Generate only a list of questions, each question in a new line.
Do not number the list of questions or use bullet points.
Do not mention anything before or after the list.
"""

user_message_template="""
<Question>
{question}
</Question> """

user_query = "How do I create relationships between tables?"

query_expansion = llm.invoke(
    [
        ('system', query_expansion_system_message),
        ('user') , user_message_template.format(question = user_query)
    ]
)

query_expantion_list = query_expansion.content.strip().split('\n')
print(query_expantion_list)

for expanded_query in query_expantion_list:
    evaluate = eval(expanded_query)
    evaluate 
#python3 -m src.improving_RAG.improving_retrieval   

