import os
import pathlib
from beir.datasets.data_loader import GenericDataLoader
import chromadb

# jesli amy rozbicie na kilka podpytan, to context pobieramy tylko z vectoStoreSeach i web,
# nastepnie ten kontekst zwracamy i generujemy finalna odpwoedz

from modul_decyzujny.knowledge_summarizer import (
    summarize_knowledge_with_most_occurring_words,
    summarize_knowledge_with_random_documents,
)
from modul_decyzujny.first_router import (
    query_router,
    ToolChoice,
    get_context_to_question,
)
from sentence_transformers import SentenceTransformer

embedding_model_name = "all-MiniLM-L6-v2"

dataset = "trec-covid"
data_path = os.path.join(pathlib.Path(__file__).parent.absolute(), "datasets", dataset)
corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
docs_summary = summarize_knowledge_with_most_occurring_words(corpus, top_k=20)
embedding_model = SentenceTransformer(embedding_model_name)
collection_name = f"beir-{dataset}-corpus"
client = chromadb.PersistentClient(path="chroma_store")
collection_to_search = client.get_collection(name=collection_name)
llm_fallback_model = "meta-llama/Llama-Vision-Free"


for qid, query_text in queries.items():

    context = get_context_to_question(
        route=ToolChoice.VECTORSTORE,
        query_text=query_text,
        embedding_model=embedding_model,
        collection_to_search=collection_to_search,
        llm_fallback_model=llm_fallback_model,
    )
