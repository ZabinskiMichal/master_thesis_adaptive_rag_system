import os
import pathlib
import chromadb
from beir.datasets.data_loader import GenericDataLoader
from modul_decyzujny.first_router import query_router, get_context_to_question
from sentence_transformers import SentenceTransformer
from modul_decyzujny.first_router import ToolChoice
from modul_decyzujny.judge_response import evaluate_answer_quality
from modul_decyzujny.knowledge_summarizer import (
    summarize_knowledge_with_most_occurring_words,
    summarize_knowledge_with_random_documents,
)

from modul_decyzujny.decompose_query import decompose_query, check_if_query_is_complex
from tools.final_llm_reponse import final_answer_from_llm

# ============== parameters to adjust ===================
# specify dataset HERE
dataset = "fiqa"
judge_model = "mistralai/Mixtral-8x7B-Instruct-v0.1"
embedding_model_name = "all-MiniLM-L6-v2"
# llm_fallback_model = "meta-llama/Llama-3.3-70B-Instruct-Turbo-Free"
llm_fallback_model = "meta-llama/Llama-Vision-Free"
top_k = 32
# ========================================================


embedding_model = SentenceTransformer(embedding_model_name)

collection_name = f"beir-{dataset}-corpus"
data_path = os.path.join(pathlib.Path(__file__).parent.absolute(), "datasets", dataset)
corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
client = chromadb.PersistentClient(path="chroma_store")
collection_to_search = client.get_collection(name=collection_name)

number_of_questions_to_process = 0
proper_redirect_counter = 0

docs_summary = summarize_knowledge_with_most_occurring_words(corpus, top_k=20)
# docs_summary = summarize_knowledge_with_random_documents(corpus=corpus)

for qid, query_text in queries.items():
    if number_of_questions_to_process == 2:
        break

    # query_text = "What bitcoin and ethereum are and what are their current prices?"
    # query_text = "What is 3ryzy, I mean company in poland?" # dla takiego pytania swiruje, wiec chcemy zrobic fallback do websearch

    query_text = "What does the company 3ryzy do?"

    print(f"====Processing query: {query_text} ====")

    is_query_complex = check_if_query_is_complex(query=query_text)

    if is_query_complex:
        subquestions = decompose_query(query=query_text)
        print("Decomposed for queries: ")
        for q in subquestions:
            print(f"- {q}")
    else:
        print("Query considered as not complex.")
        subquestions = [query_text]

    context_for_query = []

    for sub_query in subquestions:

        print(f"Processing subquery: {sub_query}")

        response_from_router = query_router(
            query_text=sub_query, docs_summary=docs_summary
        )

        if response_from_router == ToolChoice.VECTORSTORE:
            proper_redirect_counter += 1

        query_context = get_context_to_question(
            route=response_from_router,
            query_text=query_text,
            embedding_model=embedding_model,
            llm_fallback_model=llm_fallback_model,
            collection_to_search=collection_to_search,
        )

        context_for_query.append(query_context)

    final_response = final_answer_from_llm(
        context_blocks=context_for_query, original_question=query_text
    )

    is_answer_relevant = evaluate_answer_quality(
        question=query_text, answer=final_response
    )

    if not is_answer_relevant:
        print("Final answer is not relevant to question, using WebSearch fallback.")
        final_response = get_context_to_question(
            route=ToolChoice.EXTENDED_WEB_SEARCH,
            query_text=query_text,
            embedding_model=embedding_model,
            llm_fallback_model=llm_fallback_model,
            collection_to_search=collection_to_search,
        )

    print("Answer to query: \n")
    print(final_response)
    print("\n\n")

    number_of_questions_to_process += 1

print(f"proper redirect counter: {proper_redirect_counter}")
