import re
#sentence_transformers is used to convert text into numerical embeddings
from sentence_transformers import SentenceTransformer , CrossEncoder
import chromadb
#bm25 is a keyword-based document retreival algo
from rank_bm25 import BM25Okapi

import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

import time

#helps in generating unique identifier
import uuid

load_dotenv()

DOC_PATH = "./text.txt" 

#pretrained sentence transformer. helps in finding semantic similarity
model = SentenceTransformer("all-MiniLM-L6-v2")

# cross-encoder: reads the question and a chunk together and gives one relevance score
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

client = chromadb.Client()   # in-memory vector DB


#cleaning data
def normalise(text):
    text = text.replace("\r\n", "\n")          # Windows line endings is converted to plain \n
    paragraphs = re.split(r"\n\s*\n", text)    # checks for blank lines between paragraphs

    cleaned = []
    for p in paragraphs:
        p = " ".join(p.split())                # collapse all whitespace inside a paragraph
        if p:                                  # skip empty paragraphs
            cleaned.append(p)
    return "\n\n".join(cleaned)                # exactly one blank line between paragraphs


# chunking 
def chunk_fixed(text, size=200, overlap=40):

    #overlap chunking to prevent loss of info at chunk boundaries
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")

    #for each word its starting position and its ending position
    words = list(re.finditer(r"\S+", text))    # every word, with its position in the text
    step = size - overlap                      # how far the window moves each time
    chunks = []

    for i in range(0, len(words), step):
        window = words[i:i + size]             # up to `size` words
        start = window[0].start()              # char position where the first word begins
        end = window[-1].end()                 # char position where the last word ends
        chunks.append({"text": text[start:end], "start": start, "end": end})

        if i + size >= len(words):             # this window reached the end of the text
            break                              # stop, so we don't make a tiny leftover chunk

    return chunks


def split_sentences(text):
    spans = []
    start = 0

    #(?<=...) is positive lookbehind
    #\s+ is one or more whitespace characters

    for m in re.finditer(r"(?<=[.!?])\s+", text):
        spans.append((start, m.start()))       # sentence runs from start to where the gap begins
        start = m.end()                        # next sentence begins after the gap
    if start < len(text):                      # the final sentence has no gap after it
        spans.append((start, len(text)))
    return spans


#by default 5 sentences per chunk and 1 sentence overlap
def chunk_sentences(text, n=5, overlap=1):

    #trying to preserve sentence-level context
    spans = split_sentences(text)
    step = n - overlap
    chunks = []
    for i in range(0, len(spans), step):
        group = spans[i:i + n]
        start = group[0][0]
        end = group[-1][1]
        chunks.append({"text": text[start:end], "start": start, "end": end})
        if i + n >= len(spans):
            break
    return chunks


def split_paragraphs(text):
    spans = []
    start = 0
    for m in re.finditer(r"\n\n", text):       # normalise() guarantees paragraphs are split by exactly this
        spans.append((start, m.start()))
        start = m.end()
    if start < len(text):                      # the last paragraph has no gap after it
        spans.append((start, len(text)))
    return spans


def chunk_paragraphs(text, min_words=60):
    spans = split_paragraphs(text)
    chunks = []
    group_start = None                         # where the current group of paragraphs begins
    group_end = None

    for start, end in spans:
        if group_start is None:                # first paragraph of a new group
            group_start = start
        group_end = end                        # the group always ends at the latest paragraph

        #accumulated group should have atleast 60 words
        if len(text[group_start:group_end].split()) >= min_words:
            chunks.append({"text": text[group_start:group_end], "start": group_start, "end": group_end})
            group_start = None                 # next paragraph begins a fresh group


    if group_start is not None:                # leftover paragraphs that never reached min_words
        chunks.append({"text": text[group_start:group_end], "start": group_start, "end": group_end})

    return chunks


#vector index and dense search -> converting chunks into embeddings and storing them

def build_index(chunks, name):
    #creating a seperate and unique collection for each upload
    collection = client.create_collection(name + "_" + uuid.uuid4().hex[:6])

    #getting only the text , not the start and end points
    texts = [chunk["text"] for chunk in chunks]

    #.tolist() converts numpy array to python lists
    vectors = model.encode(texts).tolist()     # one 384-number vector per chunk
    
    collection.add(
        ids=[str(i) for i in range(len(chunks))],
        documents=texts,
        embeddings=vectors,
        metadatas=[{"start": c["start"], "end": c["end"]} for c in chunks],
    )

    return collection



#semantic retreival

#question is user's query
def dense_search(collection, question, k=5):

    #making embedding of questions
    q_vector = model.encode([question]).tolist()

    #getting top k semantically similar answers
    result = collection.query(query_embeddings=q_vector, n_results=min(k , collection.count()) , include=["documents", "metadatas", "distances"],)

    hits = []
    #we are accessing using 0 as we are accessing only the first list/first output
    for i in range(len(result["ids"][0])):
        hits.append({
            "text": result["documents"][0][i],
            "start": result["metadatas"][0][i]["start"],
            "end": result["metadatas"][0][i]["end"],

            #smaller distances means closer vectors
            "distance": result["distances"][0][i],
        })
    return hits

def tokenize(text):
    #text is seperated into only lowercase words
    return re.findall(r"[a-z0-9]+", text.lower()) 


def build_bm25(chunks):

    #each chunk is converted into individual words/tokens
    tokenized = [tokenize(c["text"]) for c in chunks]   

    #we are returning BM25 index and original chunks because BM25 needs tokenised text to calculate relevance but for getting results , we want original text and metadata
    return {"bm25": BM25Okapi(tokenized), "chunks": chunks}


def bm25_search(index, question, k=5):
    #we tokensize user's question and calculate its BM25 relevance score against every chunk in index
    #index["bm25"] contains our BM25 index
    #tokenize(question) tokenizes the user's question
    #get_scores() comapres the query tokens against every chunk
    scores = index["bm25"].get_scores(tokenize(question))   

    #getting the top K most relevant chunks
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]

    hits = []

    for i in ranked:
        c = index["chunks"][i]
        hits.append({"chunk_id": str(i) , "text": c["text"], "start": c["start"], "end": c["end"], "score": float(scores[i])})
    return hits


#combining dense and sparse retreival
def hybrid_search(collection, bm25_index, question, k=5, pool=20, rrf_k=60):
    #20 results from each as both have their own strengths 
    
    #dense search retreives semantically relevant chunks
    dense_hits = dense_search(collection, question, k=pool)

    #bm25 retreives keyword-relevant chunks    
    bm25_hits = bm25_search(bm25_index, question, k=pool)      

    fused = {}                                    # (start, end) -> chunk with its combined score

    #first iterating over dense_hits then bm25 hits
    for hits in [dense_hits, bm25_hits]:
        for rank, hit in enumerate(hits):         # rank 0 is the best hit in that list
            key = (hit["start"], hit["end"])      # position identifies the chunk in both lists

            #each chunk has only one entry in combined results
            if key not in fused:
                fused[key] = {"chunk_id": hit.get("chunk_id") , "text": hit["text"], "start": hit["start"], "end": hit["end"], "score": 0.0}

            #reciprocal rank fusion(RRF) combines ranks without directly comparing orignal scores
            fused[key]["score"] += 1 / (rrf_k + rank + 1)   

    #sorting chunks by combined RRF scores
    ranked = sorted(fused.values(), key=lambda h: h["score"], reverse=True)
    return ranked[:k]




#re-ranker - re-orders list of candidates using a cross-encoder
def rerank(question , hits , k=5):

    #one (question , chunk) pair as a candidates
    pairs = [(question , h["text"]) for h in hits]

    #reranker assigns scores by keeping the question and chunk side by side
    scores = reranker.predict(pairs)

    #cop each hit and add its rerank score
    rescored = [dict(h , rerank_score=float(s)) for h , s in zip(hits , scores)]

    #sorting according to scores in descending order
    rescored.sort(key=lambda h: h["rerank_score"], reverse=True)
    return rescored[:k]




#tries gives you maximum number of attempts for one answer
def generate_answer(question , chunks , tries=4):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not found. Check your .env file.")

    #creating a GEMINI client
    gemini = genai.Client(api_key=api_key)
    model_name = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

    context = "\n\n".join(f"[{i + 1}] {c['text']}" for i, c in enumerate(chunks))
    prompt = (
        "You are a question-answering assistant for a supplied document.\n"
        "Use ONLY the context below. Do not use outside knowledge.\n"
        "If the context does not contain enough information, reply exactly:\n"
        "Not found in the document.\n\n"
        "CITATION RULES:\n"
        "- Cite every factual claim using the context identifier, e.g. [1].\n"
        "- Use only identifiers that appear in the supplied context.\n"
        "- Put citations immediately after the claim they support.\n"
        "- Do not invent sources or citation identifiers.\n"
        "- If multiple chunks support the answer, cite each relevant chunk.\n\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {question}\n"
        "ANSWER:"
    )

    for attempt in range(tries):
        try:
            response = gemini.models.generate_content(
                model=model_name,
                contents=prompt,

                #temp=0 asks for predictable output
                config=types.GenerateContentConfig(temperature=0.0),
            )
            return response.text or ""
        except Exception as e:
            # only temporary errors are worth retrying: server busy (503) or rate limit (429)
            temporary = any(code in str(e) for code in ["503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"])
            if not temporary or attempt == tries - 1:
                raise

            #exponential backoff
            time.sleep(3 * 2 ** attempt) 


def extract_citation_ids(answer):
    ids = []
    #finds every bracket made of digits, commas and spaces: [3] and also [1, 2]
    for group in re.findall(r"\[([\d,\s]+)\]", answer or ""):
        #pulls the individual numbers out of each bracket
        ids.extend(int(value) for value in re.findall(r"\d+", group))
    #unique ids, in the order they first appear
    return list(dict.fromkeys(ids))


ABSTENTION_TEXT = "Not found in the document."

def ask(question , collection , bm25_index , use_rerank=True , k=3):
    
    candidates = hybrid_search(collection , bm25_index , question , k=20)

    if use_rerank:
        chunks = rerank(question , candidates , k=k)
    else:
        chunks = candidates[:k]

    answer = generate_answer(question , chunks)
    citation_ids = extract_citation_ids(answer)

    #strip removes leading and trailing whitespaces and rstrip removes consecutive full stops at the end
    abstained = answer.strip().lower().rstrip(".") == ABSTENTION_TEXT.lower().rstrip(".")

    # citation numbers refer to positions in the context sent to Gemini/chunk number
    valid_ids = set(range(1, len(chunks) + 1))

    #citation ids can be only from 1 to len(chunks). rest is invalid
    citations_valid = (
        not citation_ids if abstained
        else bool(citation_ids) and all(cid in valid_ids for cid in citation_ids)
    )

    citations = []
    for citation_id in citation_ids:
        if citation_id not in valid_ids:
            continue

        #converting to python index
        chunk = chunks[citation_id - 1]
        citations.append({
            "citation_id": citation_id,
            "text": chunk["text"],
            "start": chunk["start"],
            "end": chunk["end"],
        })

    return {
        "answer": answer,
        "chunks": chunks,
        "citations": citations,
        "citation_ids": citation_ids,
        "citations_valid": citations_valid
    }


CONFIGS = {
    #chunking fxn with configuration parameters
    "fixed60":  (chunk_fixed, {"size": 60, "overlap": 12}),
    "fixed100": (chunk_fixed, {"size": 100, "overlap": 20}),
    "fixed200": (chunk_fixed, {"size": 200, "overlap": 40}),
    "sent3":    (chunk_sentences, {"n": 3, "overlap": 1}),
    "sent5":    (chunk_sentences, {"n": 5, "overlap": 1}),
    "sent10":   (chunk_sentences, {"n": 10, "overlap": 2}),
    "para40":   (chunk_paragraphs, {"min_words": 40}),
    "para60":   (chunk_paragraphs, {"min_words": 60}),
    "para120":  (chunk_paragraphs, {"min_words": 120}),
}



def build_pipeline(raw_text , config="sent5"):
    #chunker stores the function and kwargs gets the argument for the chunking strategy
    chunker , kwargs = CONFIGS[config]
    text = normalise(raw_text)

    #**kwargs turns {"size": 60, ...} into size=60, ...
    chunks = chunker(text , **kwargs)

    if not chunks:
        raise ValueError("The document has no readable text.")

    return {"text": text, "chunks": chunks,
            "index": build_index(chunks, config), "bm25": build_bm25(chunks)}


#main
if __name__ == "__main__":
    pipe = build_pipeline(open(DOC_PATH, encoding="utf-8").read(), "sent5")
    print(len(pipe["chunks"]), "chunks")

    for question in ["What is the default page size in PostgreSQL?", "Who won the 2018 football world cup?"]:
        result = ask(question, pipe["index"], pipe["bm25"])
        print("Q:", question)
        print("A:", result["answer"])
        print("Citations:", result["citations"])