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
from backend.llm import QuotaExceededError


# ============================================================
# APP
# ============================================================

app = FastAPI(
    title="Agentic AI Interview Coach - Adaptive LangGraph"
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
# TOOL RESULT EXTRACTION
# ============================================================

def _tool_result(
    result,
    tool_name
):

    for message in reversed(
        result.get(
            "messages",
            []
        )
    ):

        if (
            getattr(
                message,
                "type",
                ""
            ) == "tool"
            and
            getattr(
                message,
                "name",
                ""
            ) == tool_name
        ):

            return getattr(
                message,
                "content",
                ""
            )

    return ""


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

        # ----------------------------------------------------
        # Index resume + JD
        # ----------------------------------------------------

        RAG.index_documents(
            resume_path,
            jd_path
        )

        session_id = str(
            uuid.uuid4()
        )

        SESSIONS[
            session_id
        ] = _new_session()

        # ----------------------------------------------------
        # Preparation task
        # ----------------------------------------------------

        task = f"""
PREPARATION MODE for session {session_id}.

Create a complete personalized interview preparation roadmap.

STEP 1:
Use search_resume to retrieve the most important candidate
evidence.

STEP 2:
Use search_job_description to retrieve the most important
job requirements.

STEP 3:
After both results are available, call preparation_agent
ONCE using those two results.

Do NOT call HR, Technical, Project or System Design agents
separately during preparation.

The preparation_agent must create:

- 4 HR questions
- 6 Technical questions
- 5 Project questions
- 5 Job-Specific/System Design questions

For every question provide:

- Question
- Suggested Answer
- Key Points

Return ONLY the final preparation roadmap.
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

    task = f"""
START INTERVIEW for session {session_id}.

Use get_interview_history if useful.

Choose ONE appropriate specialized question agent.

For the opening question, prefer hr_agent unless the context
suggests another category.

Call exactly ONE specialized question agent.

Return ONLY the generated question text.
"""

    try:

        result = invoke(
            session_id,
            "interview",
            task,
            max_tool_rounds=3
        )

    except QuotaExceededError as e:

        _friendly_quota(e)

    question = normalize_text(
        result.get("text")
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
    # Adaptive Orchestrator task
    # --------------------------------------------------------

    task = f"""
INTERVIEW TURN {turn_no}/{max_questions}
for session {session_id}.

CURRENT QUESTION:
{current}

CANDIDATE ANSWER:
{req.answer}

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


============================================================
STEP 1 — EVALUATE
============================================================

Call evaluator_coach_agent EXACTLY ONCE.

It must return valid JSON containing:

- score
- relevance
- technical_depth
- completeness
- clarity
- strengths
- weaknesses
- topic
- difficulty
- action
- next_focus
- reason


============================================================
STEP 2 — ADAPT
============================================================

Read the evaluator result.

If action is:

"finish"

return exactly:

INTERVIEW_COMPLETE


If action is:

"easier"

generate a simpler question on the relevant topic.


If action is:

"same"

generate a question at approximately the same level.


If action is:

"harder"

generate a more challenging question.


If action is:

"follow_up"

generate a targeted follow-up that tests the weakness.


If action is:

"new_topic"

move to an appropriate topic that has not been sufficiently
covered.


============================================================
STEP 3 — SELECT AGENT
============================================================

Dynamically choose ONE:

- hr_agent
- technical_agent
- project_agent
- system_design_agent

Use:

- topic
- difficulty
- weaknesses
- next_focus
- reason
- topics already covered
- interview history

Do NOT use a fixed sequence.


============================================================
STEP 4 — GENERATE
============================================================

Call exactly ONE specialized question agent.

Return ONLY the next question.

Do NOT return:

- evaluator JSON
- suggested answer
- key points
- agent name
- internal reasoning
- tool information

If the interview should end:

INTERVIEW_COMPLETE
"""

    # --------------------------------------------------------
    # Run LangGraph
    # --------------------------------------------------------

    try:

        result = invoke(
            session_id,
            "interview",
            task,
            max_tool_rounds=4
        )

    except QuotaExceededError as e:

        _friendly_quota(e)

    # --------------------------------------------------------
    # Extract evaluator result
    # --------------------------------------------------------

    evaluation = _tool_result(
        result,
        "evaluator_coach_agent"
    )

    # --------------------------------------------------------
    # Extract next question
    # --------------------------------------------------------

    nextq = normalize_text(
        result.get("text")
    )

    # --------------------------------------------------------
    # Parse evaluator JSON
    # --------------------------------------------------------

    try:

        evaluation_data = json.loads(
            evaluation
        )

    except (
        json.JSONDecodeError,
        TypeError
    ):

        evaluation_data = {}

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
        nextq.upper()
        == "INTERVIEW_COMPLETE"
        or
        turn_no >= max_questions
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

    return {
        "status": "ok"
    }
