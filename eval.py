import csv

#read json files
import json

#access command-line arguments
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

#results directory - where results will be stored
RESULTS_DIR = Path("results")

TOP_K = 5                       # retrieval is scored on the best 5 results
POOL = 20                       # hybrid candidates handed to the reranker
GOLD_PASSAGE_COVERAGE = 0.50    # a chunk is relevant if it covers at least this share of the gold passage/source passage
API_DELAY_SECONDS = 5           # pause between Gemini calls, to stay under the free tier rate limit

DEFAULT_CONFIG = "sent5"        # chunking setup used by the answer check
SWEEP_CONFIGS = ["fixed60", "fixed100", "fixed200", "sent3", "sent5", "para60"]



def load_questions(path , text):
    with open(path, encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        raise ValueError("Evaluation JSON must contain a non-empty list.")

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



#hit is a retreived chunk, questions contains the source passage boundaries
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


#we give the question and the chunks to some retrieval strategy , based on its working its gives us best K results
#then we check all the returned K chunks sequentially . If they overlap with the source passage by a threshold , it is considered as the first relevant chunk for that question
#all the metrics work on the first relevant chunk that is retrieved




#ranks has rank of first relevant chunk for each question
def retrieval_metrics(ranks):
    #here total is number of questions evaluated
    total = len(ranks)
    return {    
        #hit@1 measures the proportion of questions for which the first retreived result was relevant
        "hit@1": sum(rank is not None and rank <= 1 for rank in ranks) / total,
        #proportion of questions which have at one relevant chunk within the first three retrieved results
        "hit@3": sum(rank is not None and rank <= 3 for rank in ranks) / total,
        "hit@5": sum(rank is not None and rank <= 5 for rank in ranks) / total,

        #mrr takes into account the exact rank as chunk at rank 1 should be rewarded more than chunk at rank 5
        "mrr": sum(1 / rank for rank in ranks if rank is not None) / total,
    }



#questions are the evaluation questions
def run_sweep(text , questions , configs):

    RESULTS_DIR.mkdir(exist_ok=True)
    output_path = RESULTS_DIR / "retrieval_results.csv"

    #tuple which we dont try to identify
    retrievers = ("dense" , "bm25" , "hybrid" , "hybrid+rerank")
    n = len(questions)


    fieldnames = [
        "chunking_config", "retriever", "num_chunks", "avg_chunk_words",
        "hit@1", "hit@3", "hit@5", "mrr", "latency_ms_per_question",
    ]

    #to store which strategy failed to get which question number
    failures = {}

    print(
        #:14 means reserve 14 character positions and left align text
        #:>8 means reserve 8 character positions and right align
        f"{'configuration':14}{'retriever':16}{'chunks':>8}{'avg words':>11}"
        f"{'hit@1':>8}{'hit@3':>8}{'hit@5':>8}{'MRR':>8}{'ms/q':>9}"
    )

    #newline="" prevents unwanted blank lines
    with open(output_path, "w", newline="", encoding="utf-8") as file:
        #creates a csv writer that accepts dictionaries
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        #writes column names
        writer.writeheader()

        for config_name in configs:
            if config_name not in CONFIGS:
                raise ValueError(f"Unknown config '{config_name}'. Choose from {list(CONFIGS)}")

            chunker , kwargs = CONFIGS[config_name]

            # **kwargs contains arguments like chunk-size
            chunks = chunker(text , **kwargs)

            #storing in vector database
            index = build_index(chunks , config_name)

            #building bm25 index(keyword matching)
            bm25_index = build_bm25(chunks)

            #total number of words / number of chunks gives average chunk size
            average_words = sum(len(chunk["text"].split()) for chunk in chunks) / len(chunks)

            #say "dense": [1,3,None] that means 3 questions have been evaluated by dense scheme and 1 means first relevant chunk was at rank 1 , 3 means first relevant chunk was at rank 3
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
                #total time by number of questions
                "dense": elapsed_ms["dense"] / n,
                "bm25": elapsed_ms["bm25"] / n,
                "hybrid": elapsed_ms["hybrid"] / n,
                "hybrid+rerank": (elapsed_ms["hybrid"] + elapsed_ms["rerank"]) / n,
            }

            for retriever in retrievers:

                #getting hit@K and MRR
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

                #i+1 to account for 0 based indexing
                failures[f"{config_name}/{retriever}"] = [
                    i + 1 for i, rank in enumerate(ranks[retriever]) if rank is None
                ]

        file.flush()

    print(f"\nSaved retrieval results to: {output_path}")
    return failures


#check if the LLM generates a correct answer and cite appropriate source 
def check_answers(text, questions, config_name):
    RESULTS_DIR.mkdir(exist_ok=True)
    answer_path = RESULTS_DIR / "answer_results.csv"
    pipeline = build_pipeline(text, config_name)
    rows = []

    for number, question in enumerate(questions, start=1):
        row = {
            "question_no": number,
            "question": question["question"],
            "gold_answer": question["answer"],
            "model_answer": "",
            "abstained": "",
            "citation_ids": "",
            "citations_valid": "",
            "gold_passage_in_context": "",
            "citation_covers_gold_passage": "",
            "cited_text": "",
            "error": "",
        }

        try:
            result = ask(question["question"], pipeline["index"], pipeline["bm25"],
                         use_rerank=True, k=3)
            answer = result["answer"].strip()
            row["model_answer"] = answer
            row["abstained"] = answer.lower().startswith(ABSTENTION_TEXT.lower().rstrip("."))
            row["citation_ids"] = ",".join(str(i) for i in result["citation_ids"])
            row["citations_valid"] = result["citations_valid"]
            # was the passage that holds the answer among the 3 chunks given to the model?
            row["gold_passage_in_context"] = any(is_relevant(c, question) for c in result["chunks"])
            # does at least one chunk the model cited cover that passage?
            row["citation_covers_gold_passage"] = any(is_relevant(c, question) for c in result["citations"])
            row["cited_text"] = " || ".join(
                f"[{c['citation_id']}] chars {c['start']}-{c['end']}: {c['text'][:150]}..."
                for c in result["citations"]
            )
        except Exception as exc:
            row["error"] = str(exc)[:200]

        rows.append(row)
        status = f"ERROR: {row['error'][:80]}" if row["error"] else "ok"
        print(f"Answer {number}/{len(questions)}  {status}")
        if number < len(questions):
            time.sleep(API_DELAY_SECONDS)

    with open(answer_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    done = [r for r in rows if not r["error"]]
    answered = [r for r in done if not r["abstained"]]
    print(f"\nChunking setup: {config_name}")
    print(f"Questions answered without error: {len(done)}/{len(rows)}")
    print(f"Replied 'Not found in the document': {len(done) - len(answered)}")
    print(f"Gold passage was in the context given to the model: "
          f"{sum(r['gold_passage_in_context'] for r in done)}/{len(done)}")
    print(f"Answers with valid citation numbers: "
          f"{sum(r['citations_valid'] for r in answered)}/{len(answered)}")
    print(f"Answers whose citations cover the gold passage: "
          f"{sum(r['citation_covers_gold_passage'] for r in answered)}/{len(answered)}")
    print(f"\nSaved to: {answer_path}")




def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "sweep"

    with open(DOC_PATH, encoding="utf-8") as file:
        text = normalise(file.read())
    questions = load_questions(QUESTIONS_PATH, text)
    print(f"{len(questions)} questions loaded, all gold passages found.")

    #.0% converts a decimal number into a percentage with 0 decimal places
    print(f"A chunk counts as relevant if it covers at least {GOLD_PASSAGE_COVERAGE:.0%} of the gold passage.\n")

    #sweep is used to evaluate retrieval performance
    if mode == "sweep":

        #if additional configs are provided then fine else use SWEEP_CONFIGS
        configs = sys.argv[2:] or SWEEP_CONFIGS
        failures = run_sweep(text, questions, configs)
        print("\nQuestions with no relevant result in the top 5 (question numbers):")
        for name, numbers in failures.items():
            if numbers:
                #:28 reserves minimum width of 28 characters
                print(f"  {name:28}{numbers}")

    #evaluates actual answers generated by 
    elif mode == "answers":
        #using default config if nothing is provided
        config_name = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_CONFIG
        if config_name not in CONFIGS:
            raise SystemExit(f"Unknown config '{config_name}'. Choose from {list(CONFIGS)}")
        check_answers(text, questions, config_name)

    else:
        raise SystemExit("Unknown mode. Use: sweep or answers.")


if __name__ == "__main__":
    main()

