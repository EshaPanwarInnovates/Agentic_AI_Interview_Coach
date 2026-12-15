"""Evaluation of the Interview Coach.

Run from the project folder:
    python -m eval.run_eval --retrieval-only            # search quality only, no API key needed
    python -m eval.run_eval --sessions 3 --turns 8      # full evaluation with Gemini (~24 answers)

PART A - Retrieval (RAG search quality)
    28 test searches on the sample resume + job description, each with a known correct chunk.
    Compares 3 methods: dense (FAISS, meaning), sparse (BM25, exact words) and hybrid (both).
    hit@1 = % of searches where the correct chunk came FIRST
    hit@3 = % where it was in the TOP 3
    MRR   = average of 1/position of the correct chunk (1.0 = always first)

PART B - Interview (end-to-end with Gemini)
    A simulated candidate takes the interview, alternating STRONG answers
    (written by Gemini from the resume) and WEAK answers ("I don't know").
    score_separation       = average score of strong answers minus weak answers
    adaptation_accuracy    = weak answer -> easier/follow_up, strong answer -> harder/same/new_topic
    grounded_question_pct  = questions that mention a real skill from the resume or job description
    duplicate_question_pct = questions too similar (cosine >= 0.85) to an earlier one
    evaluator_json_ok_pct  = evaluator replies that were valid JSON
    plus LLM calls, tokens and latency per answer.

Results are saved in eval/results.json
"""
import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from backend.rag import RAG, embed  # noqa: E402

SAMPLES = os.path.join(ROOT, "samples")
RESUME_PDF = os.path.join(SAMPLES, "sample_resume.pdf")
JD_PDF = os.path.join(SAMPLES, "sample_jd.pdf")

# (document, search query, text that the correct chunk contains)
# Most queries use DIFFERENT words than the document, to test search by meaning.
RETRIEVAL_SET = [
    ("resume", "real-time event processing pipeline throughput", "2 million events per day"),
    ("resume", "workflow scheduling with retries and alerts", "40+ daily ETL jobs"),
    ("resume", "dimensional modelling for reporting", "star schema"),
    ("resume", "saving money on cloud costs", "22 percent"),
    ("resume", "building backend web services", "REST APIs in FastAPI"),
    ("resume", "improving automated test coverage", "78 percent"),
    ("resume", "machine learning model to catch fraud", "XGBoost"),
    ("resume", "natural language processing entity extraction", "spaCy"),
    ("resume", "university degree and grades", "B.Tech"),
    ("resume", "cloud certification", "AWS Certified Data Analytics"),
    ("resume", "public speaking at a community event", "PyData"),
    ("resume", "coaching less experienced colleagues", "Mentored two junior"),
    ("resume", "replacing old scheduled scripts", "legacy cron scripts"),
    ("resume", "competition win", "hackathon"),
    ("resume", "Redis feature store", "Redis feature store"),
    ("resume", "message streaming tools", "Kafka Connect"),
    ("jd", "container orchestration platform", "Kubernetes"),
    ("jd", "data validation framework", "Great Expectations"),
    ("jd", "provisioning infrastructure with code", "Terraform"),
    ("jd", "dbt", "dbt"),
    ("jd", "minimum years of experience", "3+ years"),
    ("jd", "working with the machine learning team", "ML engineers"),
    ("jd", "on-call duty for production incidents", "on-call rotation"),
    ("jd", "employee benefits and perks", "health insurance"),
    ("jd", "company size and number of users", "8 million monthly customers"),
    ("jd", "change data capture", "Debezium"),
    ("jd", "monitoring and alerting for pipelines", "monitoring and alerting"),
    ("jd", "continuous integration and deployment", "CI/CD"),
]

# Skills from the sample resume + JD. A question mentioning one of these counts as "grounded".
SKILL_TERMS = [
    "kafka", "spark", "streaming", "airflow", "redshift", "snowflake", "dbt", "s3", "glue", "emr",
    "lambda", "postgres", "redis", "mongodb", "docker", "kubernetes", "terraform", "fastapi", "rest api",
    "python", "sql", "scala", "etl", "pipeline", "star schema", "data model", "warehouse", "data quality",
    "great expectations", "feature store", "xgboost", "fraud", "spacy", "resume parser", "finstream",
    "codenest", "cloudretail", "ci/cd", "github actions", "airflow dag", "debezium", "cdc", "on-call",
    "mentor", "cost", "latency", "schema", "recommendation", "pytest", "hackathon", "pydata",
]

WEAK_ANSWERS = [
    "I'm not really sure, I think it depends on the use case.",
    "I haven't worked with that much, maybe you just use a database?",
    "I don't know.",
]


# ======================================================================
# PART A - Retrieval
# ======================================================================
def retrieval_eval():
    session_id = "eval-retrieval"
    RAG.index_documents(session_id, RESUME_PDF, JD_PDF)
    store = RAG.sessions[session_id]

    results = {}
    for mode in ["dense", "sparse", "hybrid"]:
        hits_at_1 = 0
        hits_at_3 = 0
        reciprocal_rank_sum = 0.0

        for document, query, must_contain in RETRIEVAL_SET:
            found = store[document].search(query, 3, mode)
            position = None
            for i, chunk in enumerate(found):
                if must_contain.lower() in chunk["text"].lower():
                    position = i
                    break
            if position is not None:
                hits_at_3 += 1
                reciprocal_rank_sum += 1.0 / (position + 1)
                if position == 0:
                    hits_at_1 += 1

        total = len(RETRIEVAL_SET)
        results[mode] = {
            "hit@1": round(100 * hits_at_1 / total, 1),
            "hit@3": round(100 * hits_at_3 / total, 1),
            "mrr": round(reciprocal_rank_sum / total, 3),
        }

    results["queries"] = len(RETRIEVAL_SET)
    results["chunks"] = {"resume": len(store["resume"].chunks), "jd": len(store["jd"].chunks)}
    RAG.remove(session_id)
    return results


# ======================================================================
# PART B - Interview
# ======================================================================
LLM_USAGE = {"calls": 0, "tokens": 0}


def count_llm_calls(model_class):
    """Wrap model_class.invoke so every LLM call (and its tokens) is counted."""
    original_invoke = model_class.invoke

    def counting_invoke(self, *args, **kwargs):
        result = original_invoke(self, *args, **kwargs)
        LLM_USAGE["calls"] += 1
        usage = getattr(result, "usage_metadata", None) or {}
        LLM_USAGE["tokens"] += usage.get("total_tokens", 0) or 0
        return result

    model_class.invoke = counting_invoke


def is_busy_error(error):
    message = str(error)
    return "503" in message or "UNAVAILABLE" in message or "high demand" in message


def call_with_retry(function):
    """Gemini sometimes answers 503 'high demand'. Wait and try the same request again (max 3 retries)."""
    for attempt in range(4):
        try:
            return function()
        except Exception as error:
            if is_busy_error(error) and attempt < 3:
                wait_seconds = 20 * (attempt + 1)
                print(f"    Gemini busy (503). Waiting {wait_seconds}s and retrying...")
                time.sleep(wait_seconds)
                continue
            raise


def strong_answer(question, resume_text):
    from langchain_core.messages import HumanMessage
    from backend.llm import invoke_llm

    prompt = f"""You are a strong senior candidate in a job interview.
Answer in 120-180 words, concrete and technically precise.
Only use these resume facts when you talk about your own experience:
{resume_text[:3000]}

QUESTION: {question}"""
    reply = call_with_retry(lambda: invoke_llm([HumanMessage(content=prompt)], temperature=0.3))
    content = reply.content
    if isinstance(content, list):
        content = " ".join(str(p.get("text", p)) if isinstance(p, dict) else str(p) for p in content)
    return str(content).strip()


def is_grounded(question):
    q = question.lower()
    for term in SKILL_TERMS:
        if term in q:
            return True
    return False


def is_duplicate(question, previous_questions):
    if not previous_questions:
        return False
    vectors = embed([question] + previous_questions)
    similarities = vectors[1:] @ vectors[0]
    return float(similarities.max()) >= 0.85


def percentile(sorted_values, p):
    """Nearest-rank percentile (p95 = the value below which 95% of answers fall)."""
    if not sorted_values:
        return None
    index = max(0, math.ceil(p / 100 * len(sorted_values)) - 1)
    return round(sorted_values[index], 2)


def average(values):
    if not values:
        return None
    return round(sum(values) / len(values), 2)


def interview_eval(sessions, turns, model_class=None):
    from fastapi.testclient import TestClient
    from backend.main import app
    from backend.rag import extract_pdf_text

    if model_class is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        model_class = ChatGoogleGenerativeAI
    count_llm_calls(model_class)

    client = TestClient(app)
    resume_text = extract_pdf_text(RESUME_PDF)

    rows = []
    prep_latencies = []
    stopped_early = False

    for s in range(sessions):
        # ---------- prepare ----------
        def prepare():
            with open(RESUME_PDF, "rb") as r, open(JD_PDF, "rb") as j:
                return client.post("/prepare", files={"resume": ("resume.pdf", r, "application/pdf"),
                                                      "jd": ("jd.pdf", j, "application/pdf")})
        start = time.perf_counter()
        response = call_with_retry(prepare)
        if response.status_code == 429:
            print("Gemini quota reached. Stopping.")
            break
        response.raise_for_status()
        prep_latencies.append(time.perf_counter() - start)
        session_id = response.json()["session_id"]

        # ---------- first question ----------
        response = call_with_retry(lambda: client.post("/interview/start", params={"session_id": session_id}))
        response.raise_for_status()
        question = response.json()["question"]
        asked = [question]

        # ---------- answers ----------
        for t in range(turns):
            if t % 2 == 0:
                persona = "strong"
                answer = strong_answer(question, resume_text)
            else:
                persona = "weak"
                answer = WEAK_ANSWERS[t % len(WEAK_ANSWERS)]

            LLM_USAGE["calls"] = 0          # count only the app's own calls for this answer
            LLM_USAGE["tokens"] = 0
            start = time.perf_counter()
            response = call_with_retry(lambda: client.post(
                "/interview/turn", json={"session_id": session_id, "answer": answer}))
            latency = time.perf_counter() - start
            if response.status_code == 429:
                print("Gemini quota reached. Stopping.")
                stopped_early = True
                break
            response.raise_for_status()
            data = response.json()

            # The evaluator result comes back as a JSON string
            try:
                evaluation = json.loads(data.get("evaluation") or "")
                json_ok = isinstance(evaluation, dict) and "score" in evaluation
            except (json.JSONDecodeError, TypeError):
                evaluation, json_ok = {}, False

            next_question = data.get("question", "")
            row = {
                "session": s,
                "persona": persona,
                "question": question,
                "score": evaluation.get("score"),
                "action": evaluation.get("action"),
                "evaluator_json_ok": json_ok,
                "grounded": is_grounded(question),
                "next_is_duplicate": bool(next_question) and is_duplicate(next_question, asked),
                "latency_s": round(latency, 2),
                "llm_calls": LLM_USAGE["calls"],
                "tokens": LLM_USAGE["tokens"],
            }
            rows.append(row)
            print(f"  session {s + 1} answer {t + 1}: {persona:6s} score={row['score']} "
                  f"action={row['action']} ({latency:.1f}s, {row['llm_calls']} LLM calls)")

            if data["status"] == "complete":
                break
            question = next_question
            asked.append(question)

        if stopped_early:
            break
        print(f"session {s + 1}/{sessions} done")

    return summarize(rows, prep_latencies)


def summarize(rows, prep_latencies):
    scored = [r for r in rows if isinstance(r["score"], (int, float))]
    strong = [r["score"] for r in scored if r["persona"] == "strong"]
    weak = [r["score"] for r in scored if r["persona"] == "weak"]

    adapted_correctly = []
    for r in scored:
        if r["persona"] == "weak":
            adapted_correctly.append(r["action"] in ("easier", "follow_up"))
        else:
            adapted_correctly.append(r["action"] in ("harder", "same", "new_topic", "finish"))

    latencies = sorted(r["latency_s"] for r in rows)

    def pct(values):
        if not values:
            return None
        return round(100 * sum(values) / len(values), 1)

    return {
        "answers_evaluated": len(rows),
        "mean_score_strong": average(strong),
        "mean_score_weak": average(weak),
        "score_separation": round(average(strong) - average(weak), 2) if strong and weak else None,
        "adaptation_accuracy_pct": pct(adapted_correctly),
        "grounded_question_pct": pct([r["grounded"] for r in rows]),
        "duplicate_question_pct": pct([r["next_is_duplicate"] for r in rows]),
        "evaluator_json_ok_pct": pct([r["evaluator_json_ok"] for r in rows]),
        "latency_s_p50": percentile(latencies, 50),
        "latency_s_p95": percentile(latencies, 95),
        "avg_llm_calls_per_answer": average([r["llm_calls"] for r in rows]),
        "avg_tokens_per_answer": average([r["tokens"] for r in rows]),
        "avg_preparation_s": average(prep_latencies),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sessions", type=int, default=2)
    parser.add_argument("--turns", type=int, default=8)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    results = {"retrieval": retrieval_eval()}
    print("Retrieval:", json.dumps(results["retrieval"], indent=1))

    if not args.retrieval_only:
        results["interview"] = interview_eval(args.sessions, args.turns)
        summary = {k: v for k, v in results["interview"].items() if k != "rows"}
        print("Interview:", json.dumps(summary, indent=1))

    path = os.path.join(ROOT, "eval", "results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=1)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
