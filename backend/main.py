import os
import uuid
import tempfile
import json

from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from backend.rag import RAG
from backend.graph import invoke
from backend.memory import save_turn, get_history
from backend import config
from backend.llm import QuotaExceededError, ModelBusyError
from fastapi.responses import JSONResponse
from backend.final_feedback import generate_final_feedback
from backend.agents import evaluator_coach_agent, hr_tool, technical_tool


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="Agentic AI Interview Coach - Adaptive LangGraph"
)


# If Gemini is still busy after all retries (and the backup model),
# show a clear message in the UI instead of "500 Internal Server Error".
@app.exception_handler(ModelBusyError)
def model_busy_handler(request, exc):
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)}
    )


@app.exception_handler(QuotaExceededError)
def quota_handler(request, exc):
    return JSONResponse(
        status_code=429,
        content={"detail": str(exc)}
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)


# ============================================================
# SESSION STORE
# ============================================================

SESSIONS = {}


class TurnRequest(BaseModel):
    session_id: str
    answer: str


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_text(value):
    """
    Convert different LLM/LangGraph output formats into
    one clean string.
    """

    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, list):

        parts = []

        for item in value:

            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):

                if "text" in item:
                    parts.append(
                        str(item["text"])
                    )

                elif "content" in item:
                    parts.append(
                        str(item["content"])
                    )

            else:
                parts.append(
                    str(item)
                )

        return " ".join(
            parts
        ).strip()

    if isinstance(value, dict):

        if "text" in value:
            return normalize_text(
                value["text"]
            )

        if "content" in value:
            return normalize_text(
                value["content"]
            )

    return str(value).strip()


# ============================================================
# FILE UPLOAD
# ============================================================

def _save_upload(upload: UploadFile):

    suffix = (
        os.path.splitext(
            upload.filename or ""
        )[1]
        or ".pdf"
    )

    fd, path = tempfile.mkstemp(
        suffix=suffix
    )

    os.close(fd)

    with open(
        path,
        "wb"
    ) as f:

        f.write(
            upload.file.read()
        )

    return path


# ============================================================
# QUOTA ERROR
# ============================================================

def _friendly_quota(e):

    raise HTTPException(
        status_code=429,
        detail=str(e)
    )


# ============================================================
# SESSION FACTORY
# ============================================================

def _new_session():

    return {
        "current_question": None,
        "turn_no": 0,

        "max_questions":
            config.MAX_INTERVIEW_QUESTIONS,

        # Adaptive interview state
        "topics_covered": [],
        "topic_scores": {},
        "strengths": [],
        "weaknesses": [],

        "current_topic": None,
        "current_difficulty": "beginner"
    }


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model": config.LLM_MODEL
    }


# ============================================================
# PREPARE
# ============================================================

@app.post("/prepare")
async def prepare(
    resume: UploadFile = File(...),
    jd: UploadFile = File(...)
):

    if not (
        (resume.filename or "")
        .lower()
        .endswith(".pdf")
        and
        (jd.filename or "")
        .lower()
        .endswith(".pdf")
    ):

        raise HTTPException(
            status_code=400,
            detail="Please upload PDF files."
        )

    resume_path = _save_upload(
        resume
    )

    jd_path = _save_upload(
        jd
    )

    try:

        session_id = str(
            uuid.uuid4()
        )

        # ----------------------------------------------------
        # Index resume + JD (separate index for this session)
        # ----------------------------------------------------

        RAG.index_documents(
            session_id,
            resume_path,
            jd_path
        )

        SESSIONS[
            session_id
        ] = _new_session()

        # ----------------------------------------------------
        # Preparation task
        # (the step-by-step rules are in ORCHESTRATOR_SYSTEM
        #  in graph.py, so they are not repeated here)
        # ----------------------------------------------------

        task = f"""
PREPARATION MODE for session {session_id}.

Create the complete personalized interview preparation roadmap.
"""

        result = invoke(
            session_id,
            "preparation",
            task,
            max_tool_rounds=4
        )

        roadmap = normalize_text(
            result.get("text")
        )

        if not roadmap:

            raise HTTPException(
                status_code=500,
                detail="The preparation agent did not return a roadmap."
            )

        return {
            "status": "ok",
            "session_id": session_id,
            "roadmap": roadmap,
            "trace": result.get(
                "trace",
                []
            )
        }

    except QuotaExceededError as e:

        _friendly_quota(e)

    finally:

        for path in (
            resume_path,
            jd_path
        ):

            try:
                os.remove(path)

            except OSError:
                pass


# ============================================================
# START INTERVIEW
# ============================================================

@app.post("/interview/start")
def start_interview(
    session_id: str
):

    if session_id not in SESSIONS:

        raise HTTPException(
            status_code=404,
            detail="Unknown session. Prepare a new interview first."
        )

    # The rules for the opening question are in ORCHESTRATOR_SYSTEM (graph.py).
    task = f"""
START INTERVIEW for session {session_id}.

Generate the opening interview question.
"""

    try:

        result = invoke(
            session_id,
            "interview",
            task,
            max_tool_rounds=4
        )

    except QuotaExceededError as e:

        _friendly_quota(e)

    question = normalize_text(
        result.get("text")
    )

    # Backup: if the orchestrator did not end with a question,
    # print what it did (for debugging) and ask hr_tool directly.
    if not question:

        print("[WARN] No opening question from the orchestrator. Trace:")
        print(json.dumps(result.get("trace", []), ensure_ascii=False, indent=1)[:3000])

        question = normalize_text(
            hr_tool.invoke(
                {
                    "question": "Ask a warm opening interview question about the "
                                "candidate's background and motivation for this role.",
                    "context": "",
                    "session_id": session_id
                }
            )
        )

    if not question:

        raise HTTPException(
            status_code=500,
            detail="The agent did not generate an interview question."
        )

    SESSIONS[
        session_id
    ]["current_question"] = question

    return {
        "status": "ok",
        "question": question,
        "trace": result.get(
            "trace",
            []
        )
    }


# ============================================================
# ADAPTIVE INTERVIEW TURN
# ============================================================

@app.post("/interview/turn")
def interview_turn(
    req: TurnRequest
):

    session_id = req.session_id

    # --------------------------------------------------------
    # Validate session
    # --------------------------------------------------------

    if session_id not in SESSIONS:

        raise HTTPException(
            status_code=404,
            detail="Unknown session. Prepare a new interview first."
        )

    session = SESSIONS[
        session_id
    ]

    current = session.get(
        "current_question"
    )

    if not current:

        raise HTTPException(
            status_code=400,
            detail="No active question."
        )

    if not req.answer.strip():

        raise HTTPException(
            status_code=400,
            detail="Answer cannot be empty."
        )

    # --------------------------------------------------------
    # Turn number
    # --------------------------------------------------------

    turn_no = (
        session["turn_no"] + 1
    )

    max_questions = session.get(
        "max_questions",
        config.MAX_INTERVIEW_QUESTIONS
    )

    # --------------------------------------------------------
    # Current adaptive state
    # --------------------------------------------------------

    topics_covered = session.get(
        "topics_covered",
        []
    )

    topic_scores = session.get(
        "topic_scores",
        {}
    )

    current_topic = session.get(
        "current_topic",
        "unknown"
    )

    current_difficulty = session.get(
        "current_difficulty",
        "beginner"
    )

    strengths = session.get(
        "strengths",
        []
    )

    weaknesses = session.get(
        "weaknesses",
        []
    )

    # --------------------------------------------------------
    # STEP 1: Evaluate the answer
    # Called directly by the code, so EVERY answer is always
    # scored (before, the orchestrator could skip it).
    # --------------------------------------------------------

    try:

        evaluation = evaluator_coach_agent.invoke(
            {
                "question": current,
                "answer": req.answer,
                "session_id": session_id
            }
        )

    except QuotaExceededError as e:

        _friendly_quota(e)

    try:

        evaluation_data = json.loads(
            evaluation
        )

    except (
        json.JSONDecodeError,
        TypeError
    ):

        evaluation_data = {}

    interview_over = (
        evaluation_data.get("action") == "finish"
        or
        turn_no >= max_questions
    )

    # --------------------------------------------------------
    # STEP 2: Orchestrator picks the next question tool
    # (skipped when the interview is over). The rules are in
    # ORCHESTRATOR_SYSTEM in graph.py; the task only has data.
    # --------------------------------------------------------

    nextq = ""
    result = {"trace": []}

    if not interview_over:

        task = f"""
INTERVIEW TURN {turn_no}/{max_questions}
for session {session_id}.

CURRENT QUESTION:
{current}

CANDIDATE ANSWER:
{req.answer}

EVALUATOR RESULT (already done - do not evaluate again):
{evaluation}

CURRENT ADAPTIVE STATE:

Topics already covered:
{json.dumps(topics_covered, ensure_ascii=False)}

Topic scores:
{json.dumps(topic_scores, ensure_ascii=False)}

Current topic:
{current_topic}

Current difficulty:
{current_difficulty}

Known strengths:
{json.dumps(strengths, ensure_ascii=False)}

Known weaknesses:
{json.dumps(weaknesses, ensure_ascii=False)}
"""

        try:

            result = invoke(
                session_id,
                "interview",
                task,
                max_tool_rounds=4
            )

        except QuotaExceededError as e:

            _friendly_quota(e)

        nextq = normalize_text(
            result.get("text")
        )

        # Backup: if the orchestrator did not end with a question,
        # print what it did (for debugging) and ask technical_tool directly.
        if not nextq:

            print("[WARN] No next question from the orchestrator. Trace:")
            print(json.dumps(result.get("trace", []), ensure_ascii=False, indent=1)[:3000])

            nextq = normalize_text(
                technical_tool.invoke(
                    {
                        "question": "Ask the next adaptive interview question based on "
                                    "this evaluation of the previous answer.",
                        "context": f"Previous question: {current}\n"
                                   f"Evaluation: {evaluation}",
                        "session_id": session_id
                    }
                )
            )

    # --------------------------------------------------------
    # Topic
    # --------------------------------------------------------

    topic = evaluation_data.get(
        "topic",
        current_topic
        if current_topic != "unknown"
        else "general"
    )

    if not isinstance(
        topic,
        str
    ) or not topic.strip():

        topic = (
            current_topic
            if current_topic != "unknown"
            else "general"
        )

    session[
        "current_topic"
    ] = topic.strip()

    # --------------------------------------------------------
    # Difficulty
    # --------------------------------------------------------

    difficulty = evaluation_data.get(
        "difficulty",
        current_difficulty
    )

    if difficulty not in [
        "beginner",
        "intermediate",
        "advanced"
    ]:

        difficulty = current_difficulty

    session[
        "current_difficulty"
    ] = difficulty

    # --------------------------------------------------------
    # Track topic
    # --------------------------------------------------------

    if topic not in session[
        "topics_covered"
    ]:

        session[
            "topics_covered"
        ].append(topic)

    # --------------------------------------------------------
    # Track score
    # --------------------------------------------------------

    score = evaluation_data.get(
        "score"
    )

    if isinstance(
        score,
        (int, float)
    ):

        session[
            "topic_scores"
        ][topic] = score

    # --------------------------------------------------------
    # Track strengths
    # --------------------------------------------------------

    new_strengths = evaluation_data.get(
        "strengths",
        []
    )

    if isinstance(
        new_strengths,
        list
    ):

        session[
            "strengths"
        ].extend(
            str(x)
            for x in new_strengths
        )

    # --------------------------------------------------------
    # Track weaknesses
    # --------------------------------------------------------

    new_weaknesses = evaluation_data.get(
        "weaknesses",
        []
    )

    if isinstance(
        new_weaknesses,
        list
    ):

        session[
            "weaknesses"
        ].extend(
            str(x)
            for x in new_weaknesses
        )

    # --------------------------------------------------------
    # Deduplicate adaptive memory
    # --------------------------------------------------------

    session[
        "strengths"
    ] = list(
        dict.fromkeys(
            session["strengths"]
        )
    )[-10:]

    session[
        "weaknesses"
    ] = list(
        dict.fromkeys(
            session["weaknesses"]
        )
    )[-10:]

    # --------------------------------------------------------
    # Save interview turn
    # --------------------------------------------------------

    save_turn(
        session_id,
        turn_no,
        current,
        req.answer,
        evaluation,
        "adaptive"
    )

    session[
        "turn_no"
    ] = turn_no

    # --------------------------------------------------------
    # End interview
    # --------------------------------------------------------

    if (
        interview_over
        or
        nextq.upper()
        == "INTERVIEW_COMPLETE"
    ):

        session[
            "current_question"
        ] = None

        return {
            "status": "complete",
            "message": "Interview complete.",
            "evaluation": evaluation,
            "trace": result.get(
                "trace",
                []
            )
        }

    # --------------------------------------------------------
    # Validate next question
    # --------------------------------------------------------

    if not nextq:

        raise HTTPException(
            status_code=500,
            detail="The agent did not generate the next interview question."
        )

    # --------------------------------------------------------
    # Save next question
    # --------------------------------------------------------

    session[
        "current_question"
    ] = nextq

    return {
        "status": "ok",
        "question": nextq,
        "evaluation": evaluation,
        "trace": result.get(
            "trace",
            []
        )
    }


# ============================================================
# HISTORY
# ============================================================

@app.get(
    "/interview/{session_id}/history"
)
def history(
    session_id: str
):

    return {
        "session_id": session_id,
        "history": get_history(
            session_id
        )
    }


# ============================================================
# FINAL FEEDBACK REPORT
# ============================================================

@app.get(
    "/interview/{session_id}/report"
)
def report(
    session_id: str
):

    # A little resume + JD context so the coach can relate the
    # feedback to the job (plain search, no extra LLM call).
    resume_chunks = RAG.search(
        session_id,
        "resume",
        "skills experience projects"
    )

    jd_chunks = RAG.search(
        session_id,
        "jd",
        "required skills responsibilities"
    )

    resume_context = "\n".join(
        chunk["text"] for chunk in resume_chunks
    )

    jd_context = "\n".join(
        chunk["text"] for chunk in jd_chunks
    )

    try:

        return generate_final_feedback(
            session_id,
            resume_context,
            jd_context
        )

    except QuotaExceededError as e:

        _friendly_quota(e)


# ============================================================
# RESET
# ============================================================

@app.post(
    "/reset/{session_id}"
)
def reset(
    session_id: str
):

    SESSIONS.pop(
        session_id,
        None
    )

    RAG.remove(
        session_id
    )

    return {
        "status": "ok"
    }