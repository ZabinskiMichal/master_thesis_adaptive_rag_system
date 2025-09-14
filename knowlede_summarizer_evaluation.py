from modul_decyzujny.knowledge_summarizer import (
    summarize_knowledge_with_most_occurring_words,
    summarize_knowledge_with_random_documents,
)
import os
import pathlib
from beir.datasets.data_loader import GenericDataLoader
import time

# dataset = "fiqa"
dataset = "scifact"
# dataset = "trec-covid"
data_path = os.path.join(pathlib.Path(__file__).parent.absolute(), "datasets", dataset)
corpus, queries, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
total_chars = sum(len(doc["text"]) for doc in corpus.values())
start = time.perf_counter()
docs_summary = summarize_knowledge_with_most_occurring_words(corpus, top_k=20)
# docs_summary = summarize_knowledge_with_random_documents(corpus)
time_result = time.perf_counter() - start
print(f"Generowanie streszczenia zajeło: {time_result}")
