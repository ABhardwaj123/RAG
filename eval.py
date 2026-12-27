import csv
import json
import sys
import time
from pathlib import Path

from rag import (
    ABSTENTION_TEXT,
    CONFIGS,
    DOC_PATH,
    ask,
    bm25_search,
    build_bm25,
    build_index,
    build_pipeline,
    dense_search,
    hybrid_search,
    normalise,
    rerank,
)

QUESTIONS_PATH = "dbms_rag_eval.json"
RESULTS_DIR = Path("results")

TOP_K = 5                       # retrieval is scored on the best 5 results
POOL = 20                       # hybrid candidates handed to the reranker
GOLD_PASSAGE_COVERAGE = 0.50    # a chunk is relevant if it covers at least this share of the gold passage
API_DELAY_SECONDS = 5           # pause between Gemini calls, to stay under the free tier rate limit

DEFAULT_CONFIG = "sent5"        # chunking setup used by the answer check
SWEEP_CONFIGS = ["fixed60", "fixed100", "fixed200", "sent3", "sent5", "para60"]



def load_questions(path , text):
    with open(path, encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation JSON must contain a non-empty list.")

    required = {"question", "answer", "source_passage"}
    for number, question in enumerate(questions, start=1):

        passage = normalise(question["source_passage"])
        start = text.find(passage)
        if start == -1:
            raise ValueError(
                f"Gold passage for question {number} was not found in the document: "
                f"{question['question'][:60]}"
            )

        question["p_start"] = start
        question["p_end"] = start + len(passage)

    return questions




def passage_coverage(hit, question):
    # share of the gold passage that lies inside this chunk
    overlap = min(hit["end"], question["p_end"]) - max(hit["start"], question["p_start"])
    if overlap <= 0:
        return 0.0
    return overlap / (question["p_end"] - question["p_start"])


def is_relevant(hit, question):
    return passage_coverage(hit, question) >= GOLD_PASSAGE_COVERAGE


def first_relevant_rank(hits, question):
    # 1 if the first hit is relevant, 2 if the second, and so on; None if none is
    for rank, hit in enumerate(hits, start=1):
        if is_relevant(hit, question):
            return rank
    return None


def retrieval_metrics(ranks):
    total = len(ranks)
    return {
        "hit@1": sum(rank is not None and rank <= 1 for rank in ranks) / total,
        "hit@3": sum(rank is not None and rank <= 3 for rank in ranks) / total,
        "hit@5": sum(rank is not None and rank <= 5 for rank in ranks) / total,
        "mrr": sum(1 / rank for rank in ranks if rank is not None) / total,
    }




def run_sweep(text , questions , configs):

    RESULTS_DIR.mkdir(exist_ok=True)
    output_path = RESULTS_DIR / "retrieval_results.csv"
    retrievers = ("dense" , "bm25" , "hybrid" , "hybrid+rerank")
    n = len(questions)


    fieldnames = [
        "chunking_config", "retriever", "num_chunks", "avg_chunk_words",
        "hit@1", "hit@3", "hit@5", "mrr", "latency_ms_per_question",
    ]
    failures = {}

    print(
        f"{'configuration':14}{'retriever':16}{'chunks':>8}{'avg words':>11}"
        f"{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}{'ms/q':>9}"
    )

    with open(output_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for config_name in configs:
            if config_name not in CONFIGS:
                raise ValueError(f"Unknown config '{config_name}'. Choose from {list(CONFIGS)}")

            chunker , kwargs = CONFIGS[config_name]
            chunks = chunker(text , **kwargs)
            index = build_index(chunks , config_name)
            bm25_index = build_bm25(chunks)
            average_words = sum(len(chunk["text"].split()) for chunk in chunks) / len(chunks)

            ranks = {name: [] for name in retrievers}

            elapsed_ms = {"dense": 0.0, "bm25": 0.0, "hybrid": 0.0, "rerank": 0.0}

            for question in questions:
                query = question["question"]

                start = time.perf_counter()
                dense_hits = dense_search(index, query, k=TOP_K)
                elapsed_ms["dense"] += (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                sparse_hits = bm25_search(bm25_index, query, k=TOP_K)
                elapsed_ms["bm25"] += (time.perf_counter() - start) * 1000

                # one wide hybrid list: its top 5 is the plain hybrid result,
                # and all 20 are the candidates the reranker re-orders
                start = time.perf_counter()
                hybrid_candidates = hybrid_search(index, bm25_index, query, k=POOL, pool=POOL)
                elapsed_ms["hybrid"] += (time.perf_counter() - start) * 1000

                start = time.perf_counter()
                reranked_hits = rerank(query, hybrid_candidates, k=TOP_K)
                elapsed_ms["rerank"] += (time.perf_counter() - start) * 1000

                ranks["dense"].append(first_relevant_rank(dense_hits, question))
                ranks["bm25"].append(first_relevant_rank(sparse_hits, question))
                ranks["hybrid"].append(first_relevant_rank(hybrid_candidates[:TOP_K], question))
                ranks["hybrid+rerank"].append(first_relevant_rank(reranked_hits, question))

            latency = {
                "dense": elapsed_ms["dense"] / n,
                "bm25": elapsed_ms["bm25"] / n,
                "hybrid": elapsed_ms["hybrid"] / n,
                "hybrid+rerank": (elapsed_ms["hybrid"] + elapsed_ms["rerank"]) / n,
            }

            for retriever in retrievers:
                metrics = retrieval_metrics(ranks[retriever])
                writer.writerow({
                    "chunking_config": config_name,
                    "retriever": retriever,
                    "num_chunks": len(chunks),
                    "avg_chunk_words": round(average_words, 1),
                    **{key: round(value, 4) for key, value in metrics.items()},
                    "latency_ms_per_question": round(latency[retriever], 1),
                })
                print(
                    f"{config_name:14}{retriever:16}{len(chunks):>8}{average_words:>11.1f}"
                    f"{metrics['hit@1']:>8.3f}{metrics['hit@3']:>8.3f}{metrics['hit@5']:>8.3f}"
                    f"{metrics['mrr']:>8.3f}{latency[retriever]:>9.1f}"
                )
                failures[f"{config_name}/{retriever}"] = [
                    i + 1 for i, rank in enumerate(ranks[retriever]) if rank is None
                ]

        file.flush()

    print(f"\nSaved retrieval results to: {output_path}")
    return failures

