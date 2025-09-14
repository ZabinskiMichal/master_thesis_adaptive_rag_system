import os
import json
import random
import pathlib
import time
from datetime import datetime
from pathlib import Path
from beir.datasets.data_loader import GenericDataLoader

# Twoje moduły:
from modul_decyzujny.knowledge_summarizer import (
    summarize_knowledge_with_most_occurring_words,
    summarize_knowledge_with_random_documents,
)
from modul_decyzujny.first_router import query_router


# ---------- Utils ----------
def load_questions_txt(path: str) -> dict[int, str]:
    """Wczytaj pytania z pliku .txt (ignoruje puste linie i komentarze). Zwraca {id: pytanie}."""
    result = {}
    text = Path(path).read_text(encoding="utf-8")
    lines = (ln.strip() for ln in text.splitlines())
    questions = [ln for ln in lines if ln and not ln.lstrip().startswith("#")]
    for i, q in enumerate(questions, start=1):
        result[i] = q
    return result


def normalize_route(label: str) -> str:
    """Ujednolicenie etykiet zwracanych przez router."""
    if not label:
        return "Other"
    lab = label.strip()
    aliases = {
        "VectorStoreSearch": {"VectorStoreSearch", "VectorDB", "DB", "DBSearch", "VDB"},
        "WebSearch": {"WebSearch", "WEB", "Bing", "Google"},
        "DirectLLM": {"DirectLLM", "LLM", "NoRetrieval"},
    }
    for canon, alias_set in aliases.items():
        if lab in alias_set:
            return canon
    return lab  # jeśli router już zwraca kanoniczną nazwę


def evaluate_router_on_set(
    questions: dict[int, str], expected_route: str, docs_summary: str
):
    """
    Uruchom router na zestawie pytań i policz trafność oraz rozkład predykcji.
    Zwraca słownik z podsumowaniem (correct, accuracy, pred_counts, mistakes, elapsed_sec).
    """
    expected_route = normalize_route(expected_route)
    pred_counts = {"DirectLLM": 0, "VectorStoreSearch": 0, "WebSearch": 0, "Other": 0}
    correct = 0
    mistakes = []

    t0 = time.time()
    for qid, qtext in questions.items():
        pred = normalize_route(
            query_router(query_text=qtext, docs_summary=docs_summary)
        )
        if pred not in pred_counts:
            pred_counts["Other"] += 1
        else:
            pred_counts[pred] += 1

        if pred == expected_route:
            correct += 1
        else:
            mistakes.append(
                {
                    "id": qid,
                    "question": qtext,
                    "predicted": pred,
                    "expected": expected_route,
                }
            )
    elapsed = time.time() - t0

    total = len(questions)
    accuracy = (correct / total) if total else 0.0

    return {
        "expected_route": expected_route,
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "pred_counts": pred_counts,
        "mistakes": mistakes,
        "elapsed_sec": elapsed,
    }


def make_docs_summary(method: str, corpus, seed: int, **params) -> str:
    """
    Wygeneruj streszczenie wiedzy wg wybranej metody.
    method ∈ {"random_docs", "top_words"}
    """
    random.seed(seed)
    if method == "random_docs":
        k = int(params.get("k_random_docs", 5))
        return summarize_knowledge_with_random_documents(corpus, k)
    elif method == "top_words":
        top_k = int(params.get("top_k", 80))
        max_tokens = int(params.get("max_tokens", 2000))
        return summarize_knowledge_with_most_occurring_words(corpus, top_k=top_k)
    else:
        raise ValueError(f"Unknown summary method: {method}")


dataset = "fiqa"
NUM_CYCLES = 10  # << tu ustaw liczbę cykli
SUMMARY_METHOD = "random_docs"  # "random_docs" albo "top_words"
SUMMARY_PARAMS = {
    "k_random_docs": 80,  # używane gdy random_docs
    # "top_k": 80,          # używane gdy top_words
    # "max_tokens": 2000,   # używane gdy top_words
}

BASE_SEED = 1337  # dla powtarzalności (każdy cykl dostaje inny seed)

base_dir = pathlib.Path(__file__).parent.absolute()
data_path = os.path.join(base_dir, "datasets", dataset)

# Wczytanie BEIR (do zrobienia streszczenia wiedzy)
corpus, queries_all, qrels = GenericDataLoader(data_folder=data_path).load(split="test")
total_chars = sum(len(doc["text"]) for doc in corpus.values())
print(f"[INFO] Dataset '{dataset}' – łączna długość korpusu (znaki): {total_chars:,}")

# Ścieżki do trzech zestawów pytań (oczekiwana trasa)
web_path = base_dir / f"questions_expected_to_be_routed_to_web_search_{dataset}.txt"
llm_path = base_dir / f"questions_expected_to_be_routed_to_llm_{dataset}.txt"
db_path = base_dir / f"questions_expected_to_be_routed_to_db_search_{dataset}.txt"

queries_web = load_questions_txt(str(web_path))
queries_llm = load_questions_txt(str(llm_path))
queries_db = load_questions_txt(str(db_path))

print(
    f"[INFO] Liczba pytań – Web:{len(queries_web)}  LLM:{len(queries_llm)}  DB:{len(queries_db)}"
)

# ---------- PĘTLA 10 CYKLI ----------
web_correct_per_run, llm_correct_per_run, db_correct_per_run = [], [], []
web_acc_per_run, llm_acc_per_run, db_acc_per_run = [], [], []
web_time_per_run, llm_time_per_run, db_time_per_run = [], [], []

runs_detailed = []  # pełne obiekty wyników per set i cykl (do ewentualnego JSONL)

for run in range(NUM_CYCLES):
    seed = BASE_SEED + run
    print(
        f"\n=== CYCLE {run+1}/{NUM_CYCLES} (seed={seed}) – generating summary: {SUMMARY_METHOD} ==="
    )
    docs_summary = make_docs_summary(
        SUMMARY_METHOD, corpus, seed=seed, **SUMMARY_PARAMS
    )

    # Ewaluacja trzech zbiorów w tym samym cyklu
    res_web = evaluate_router_on_set(
        queries_web, expected_route="WebSearch", docs_summary=docs_summary
    )
    res_llm = evaluate_router_on_set(
        queries_llm, expected_route="DirectLLM", docs_summary=docs_summary
    )
    res_db = evaluate_router_on_set(
        queries_db, expected_route="VectorStoreSearch", docs_summary=docs_summary
    )

    # Zbierz listy (NUM_CYCLES wartości)
    web_correct_per_run.append(res_web["correct"])
    llm_correct_per_run.append(res_llm["correct"])
    db_correct_per_run.append(res_db["correct"])

    web_acc_per_run.append(res_web["accuracy"])
    llm_acc_per_run.append(res_llm["accuracy"])
    db_acc_per_run.append(res_db["accuracy"])

    web_time_per_run.append(res_web["elapsed_sec"])
    llm_time_per_run.append(res_llm["elapsed_sec"])
    db_time_per_run.append(res_db["elapsed_sec"])

    runs_detailed.append(
        {
            "run": run,
            "seed": seed,
            "method": SUMMARY_METHOD,
            "params": SUMMARY_PARAMS,
            "web": res_web,
            "llm": res_llm,
            "db": res_db,
        }
    )

# ---------- RAPORT ZBIORCZY ----------
summary = {
    "dataset": dataset,
    "method": SUMMARY_METHOD,
    "params": SUMMARY_PARAMS,
    "num_cycles": NUM_CYCLES,
    "web_correct_per_run": web_correct_per_run,
    "llm_correct_per_run": llm_correct_per_run,
    "db_correct_per_run": db_correct_per_run,
    "web_accuracy_per_run": web_acc_per_run,
    "llm_accuracy_per_run": llm_acc_per_run,
    "db_accuracy_per_run": db_acc_per_run,
    "web_time_sec_per_run": web_time_per_run,
    "llm_time_sec_per_run": llm_time_per_run,
    "db_time_sec_per_run": db_time_per_run,
}

print("\n" + "=" * 72)
print("[SUMMARY] Liczba poprawnych decyzji / cykl (po 10 pytań na set):")
print(f"  DB  : {db_correct_per_run}")
print(f"  WEB : {web_correct_per_run}")
print(f"  LLM : {llm_correct_per_run}")
print("\n[SUMMARY] Accuracy / cykl:")
print(f"  DB  : {['{:.2f}'.format(x) for x in db_acc_per_run]}")
print(f"  WEB : {['{:.2f}'.format(x) for x in web_acc_per_run]}")
print(f"  LLM : {['{:.2f}'.format(x) for x in llm_acc_per_run]}")
print("=" * 72 + "\n")

# ---------- ZAPIS WYNIKÓW ----------
out_dir = base_dir / "router_eval_outputs"
out_dir.mkdir(parents=True, exist_ok=True)
stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# 1) JSON (zbiorczy)
out_json = out_dir / f"summary_{dataset}_{SUMMARY_METHOD}_{stamp}.json"
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)
print(f"[SAVE] Zapisano podsumowanie: {out_json}")

# 2) JSONL (szczegóły per cykl)
out_jsonl = out_dir / f"runs_{dataset}_{SUMMARY_METHOD}_{stamp}.jsonl"
with open(out_jsonl, "w", encoding="utf-8") as f:
    for row in runs_detailed:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"[SAVE] Zapisano szczegóły per cykl: {out_jsonl}")
