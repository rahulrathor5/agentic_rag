import logging 
from typing import Literal
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph,START,END
from app.core.config import get_settings
from app.rag.state import AgentState,RouteDecision,EvidenceGrade
from app.rag.vectorstore import get_retriever

logger=logging.getLogger(__name__)
setting=get_settings()

_llm=None
_web_search=None

#------ defining the llm-------

def llm():
    global _llm
    if _llm is None:
        if not setting.groq_api_key:
            raise RuntimeError(" api key is missing")
        _llm=ChatGroq(
            model=setting.groq_model,
            temperature=0,
            api_key=setting.groq_api_key
        )
    return _llm

#---- defining the websearch tool-----

def web_search_tool():
    global _web_search
    if _web_search in None:
        if not setting.tavily_api_key:
            raise RuntimeError(" api key is missing")
        _web_search=TavilySearch(
            tavily_api_key=setting.tavily_api_key,
            max_results=5,
            topic="general",
            include_answer=True,
            include_raw_content=False,
        )
    return _web_search

def add_trace(state:AgentState,message:str):
    return [*state.get("trace",[]),message]


#create the router llm


def route_question(state:AgentState):
    router_llm=llm().with_structured_output(RouteDecision,method="json_mode")

    #question
    question=state['question']

    #create prompt
    prompt=f"""
        you are a router for an agnetic rag assistant.
        route to "kb" if the userr asks about:
        - agentis rag
        - langgraph agnetic rag workflow
        -retrieval grading
        -query reqritting 
        -rag architecture
        -retriever tools
        - web fallback in rag
        other wise
        router to "direct" only for greeting ,thanks or very simple conversation
        question: {question}

        return the response as valid json
        
        {{"route":"kb"}}"""

    #call the llm
    decision=router_llm.invoke(prompt)

    print("router",decision.route)

    
    return{
        "current_query":question,
        "source_used":decision.route
    }


def route_after_router(state:AgentState)->Literal["retrieve_kb","direct_answer"]:
    if state["source_used"]=="kb":
        return "retrieve_kb"
    return "direct_answer"

#retrive from the private kb
def retrive_kb(state:AgentState):
    query=state["current_query"]
    docs=get_retriever().invoke(query)

    print(f"[kb retriever] query:{query}")
    print(f"[kb retriever] retrived:{len(docs)} chunk")

    return {"kb_docs":docs}

def grade_kb_evidence(state:AgentState):
    question=state["question"]
    context="\n\n".join(
        f"source :{doc.metadata.get('source')}\n {doc.page_content}"
        for doc in state["kb_docs"]
    )
    kb_grader_llm=llm().with_structured_output(EvidenceGrade)

    prompt=f"""
              you are a evidence grader 
              question:
              {question}
              
              private kb evidence:
              {context}
              
              can this private kb evidence answer the question?
              return good if it can answer
              return weak if it cannot answer or is incomplete
              
              return your response as valid json with a single grade key
              Example:
              {{"grade":"good"}}
              
              """
    grade=kb_grader_llm.invoke(prompt)
    print("[KB grader]:",grade.grade)
    return{"kb_grade":grade.grade}


def decision_after_kb_grade(state:AgentState)->Literal["generate_from_kb","search_web"]:
    if state["kb_grade"]=="good":
        return "generate_from_kb"
    return "search_web"

#tavily search tool

def search_web(state:AgentState):
    query=state["current_query"]

    print(f"[Tavily search] query:{query}")

    result=web_search_tool().invoke({"query":query})

    #tavily can return dict/list structure depending on package version
    #convert it into readalbe text for grading and generation

    if isinstance(result,dict):
        answer=result.get("answer","")
        results=result.get("results","")
        lines=[],citations=[]
        if answer:
            lines.append(f"tavily answer:{answer}")

        for item in results:
            title=item.get("title","")
            url=item.get("url","")
            content=item.get("content","")
            lines.append(f"title:{title}\n url :{url} \n content:{content}")
            citations.append({"title":title or url,"url":url,"type":"web"})

        web_text="\n\n".join(lines) if lines else str(result)
    else:
        lines.append(str(result))

    print("[Tavily search ] result character :", len(web_text))

    return {
        "web_result":"\n\n".join(lines),
        "citations":citations,
        "source_used":"web",
        "trace":add_trace(state,"web fallback->tavilt search")
    }

def grade_web_evidence(state:AgentState):
    web_grader_llm=llm().with_structured_output(EvidenceGrade)
    question=state["question"]
    web_result=state["web_result"]

    prompt=f"""
           you are a evidence grader
            question:{question}
           web result:
           {web_result}
           
           can this web result answer the question ?
           return "good" if it can answer
          return "weak" if it cannot answer or is incomplete 
          example
           {{"grade":"good"}}"""

    grade=web_grader_llm.invoke(prompt)

    print("[web grade]",grade.grade)

    return {"web_grade":grade.grade,"trace":add_trace(state,f"web evidence grade+{grade.grade.upper()}")}

def decide_after_web_grade(state:AgentState)->Literal["generate_from_web","rewrite_query","answer_insufficient"]:
    if state["web_grade"]=="good":
        return "generate_from_web"
    if state["retry_count"]<setting.max_retries:
        return "rewrite_query"
    return "answer_insufficient"


from langchain_core.messages import HumanMessage

def rewrite_query(state:AgentState):
    question=state["question"]
    retry_count=state["retry_count"]+1
    prompt=f"""
rewrite the question for better retrieval and web search.
rules:
-preserve original intent.
-make it specific and search friendly
-do not answer
-return only the rewrite query
original_question:{question}
"""
    rewritten=llm().invoke(prompt).content.strip()

    print("[rewriter]",rewritten)

    return {"current_query":rewritten,
            "retry_count":retry_count,
            "trace":add_trace(state,f"query rewrite ->{rewritten}")}

#generate from private kb

def generate_from_kb(state:AgentState):
    question=state["question"]
    context="\n\n".join(
        f"[kb source]: {doc.metadata.get('source')} \n {doc.page_content}"
        for doc in state["kb_docs"]
    )

    prompt=f"""
you are a tehnical instructor
answer using only the private kb context.
rules:
-beginner friendly explanation
- do not invent unsupported details
-mention that the answer is based on the private kb
-include source type: private kb
question:{question}
"""
    answer=llm().invoke(prompt).content

    return {"answer":answer,
            "source_user":"private_kb",
            "trace":add_trace(state,"answer generated ->knowledge base")}

#generate from web search

def generate_from_web(state:AgentState):
    question=state["question"]
    web_context=state["web_result"]

    prompt=f"""
you are a technical instructor.
the private kb was insufficient ,so web search was used.
answer using only the web search context.
rules:
-beginner friendly explanation
-do not invent unsupported details
-mention that the answer is based on tavily web search
-inculde source type:web search
-if url are present in context ,inculde the most useful url
question:{question}
web search content:{web_context}"""


    answer=llm().invoke(prompt).content

    return {"answer":answer,
            "source_used":"web_search",
            "trace":add_trace(state,"answer generation->web seacrh")}

#create a direct node

def direct_answer(state:AgentState):
    question=state["question"]

    answer=llm().invoke(f"""
respond briefly and naturally 
messages:{question}""")
    return {
        "answer":answer.content,
        "source_used":"direct",
        "trace":add_trace(state,"direct  response->no retrievel")
    }

#create a insufficient evidence answer

def answer_insufficient(state:AgentState):
    answer="""
       i could not find enough reliable evidence ont eh private knowledge base.
       or the web search result to answer thsi confidently.
       please provide more specific documents or rephase the question
           
       """
    return {
        "answer":answer,
        "source_used":"insufficient_evidence",
        "trace":add_trace(state,"stopped->insufficient reliable evidence")
    }
 
def build_graph():
#create graph
      
      graph=StateGraph(AgentState)
      
      #connecting the node
      
      graph.add_node("route_question",route_question)
      graph.add_node("retrieve_kb",retrive_kb)
      graph.add_node("grade_kb_evidence",grade_kb_evidence)
      graph.add_node("search_web",search_web)
      graph.add_node("grade_web_evidence",grade_web_evidence)
      graph.add_node("rewrite_query",rewrite_query)
      graph.add_node("generate_from_kb",generate_from_kb)
      graph.add_node("generate_from_web",generate_from_web)
      graph.add_node("direct_answer",direct_answer)
      graph.add_node("answer_insufficient",answer_insufficient)
      
      
      #adding the edge
      
      graph.add_edge(START,"route_question")
      
      graph.add_conditional_edges("route_question",route_after_router,{
          "retrieve_kb":"retrieve_kb",
          "direct_answer":"direct_answer"
      })
      
      graph.add_edge("retrieve_kb","grade_kb_evidence")
      
      graph.add_conditional_edges("grade_kb_evidence",decision_after_kb_grade,{
          "generate_from_kb":"generate_from_kb",
          "search_web":"search_web"
      })
      
      graph.add_edge("search_web","grade_web_evidence")
      
      graph.add_conditional_edges("grade_web_evidence",decide_after_web_grade,{
          "generate_from_web":"generate_from_web",
          "rewrite_query":"rewrite_query",
          "answer_insufficient":"answer_insufficient"
      })
      graph.add_edge("rewrite_query","retrieve_kb")
      graph.add_edge("generate_from_kb",END)
      graph.add_edge("generate_from_web",END)
      graph.add_edge("direct_answer",END)
      graph.add_edge("answer_insufficient",END)

      return graph.compile()

agent_graph=build_graph()

def ask_agent(question:str):
    initial_state:AgentState={
        "question":question,
        "current_query":question,
        "kb_docs":[],
        "web_result":"",
        "kb_grade":"weak",
        "web_grade":"weak",
        "answer":"",
        "source_used":"",
        "retry_count":0
    }
    return agent_graph.invoke(initial_state)
      

1.19
  


        








