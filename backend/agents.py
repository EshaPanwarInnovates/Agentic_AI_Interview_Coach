import json

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage

from backend.llm import invoke_llm
from backend.rag import RAG
from backend.memory import get_history


# ============================================================
# RESPONSE HELPERS
# ============================================================

def _text(resp):
    """Convert an LLM response into plain text."""
    content = getattr(resp, "content", resp)

    if content is None:
        return ""

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):
        parts = []

        for item in content:
            if isinstance(item, str):
                parts.append(item)

            elif isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif "content" in item:
                    parts.append(str(item["content"]))

        return " ".join(parts).strip()

    return str(content).strip()


def _clean_json(text: str):
    """Remove common Markdown wrappers around JSON."""
    if not text:
        return "{}"

    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    # Handle accidental leading/trailing text around a JSON object.
    start = text.find("{")
    end = text.rfind("}")

    if start != -1 and end != -1 and end > start:
        text = text[start:end + 1]

    return text.strip()


def _safe_json(value):
    try:
        return json.dumps(value, ensure_ascii=False)
    except Exception:
        return str(value)


# ============================================================
# RAG TOOLS
# ============================================================

@tool
def search_resume(query: str) -> str:
    """Retrieve factual evidence from the candidate resume."""
    return _safe_json(
        RAG.search("resume", query)
    )


@tool
def search_job_description(query: str) -> str:
    """Retrieve requirements and responsibilities from the job description."""
    return _safe_json(
        RAG.search("jd", query)
    )


@tool
def get_interview_history(session_id: str) -> str:
    """Retrieve previous questions, answers and evaluations."""
    return _safe_json(
        get_history(session_id)
    )


# ============================================================
# RESUME AGENT
# ============================================================

@tool
def resume_agent(query: str) -> str:
    """Resume Agent: analyze factual candidate evidence."""

    evidence = RAG.search(
        "resume",
        query
    )

    prompt = f"""
You are the Resume Agent.

Analyze the candidate resume evidence for the requested topic.

RULES:
- Use only information supported by the retrieved resume.
- Never invent skills, projects, employers, metrics or experience.
- Return concise factual evidence for the Orchestrator.

QUERY:
{query}

RETRIEVED RESUME:
{_safe_json(evidence)}
"""

    return _text(
        invoke_llm(
            [HumanMessage(content=prompt)],
            temperature=0.1
        )
    )


# ============================================================
# JOB DESCRIPTION AGENT
# ============================================================

@tool
def jd_agent(query: str) -> str:
    """JD Agent: analyze job requirements."""

    evidence = RAG.search(
        "jd",
        query
    )

    prompt = f"""
You are the Job Description Agent.

Analyze the job description evidence for the requested topic.

RULES:
- Use only information supported by the retrieved JD.
- Never invent requirements.
- Identify relevant skills, responsibilities and priorities.

QUERY:
{query}

RETRIEVED JOB DESCRIPTION:
{_safe_json(evidence)}
"""

    return _text(
        invoke_llm(
            [HumanMessage(content=prompt)],
            temperature=0.1
        )
    )


# ============================================================
# MEMORY AGENT
# ============================================================

@tool
def memory_agent(session_id: str, query: str) -> str:
    """Memory Agent: analyze what has already happened."""

    history = get_history(session_id)

    prompt = f"""
You are the Memory Agent for an adaptive interview.

Use ONLY the supplied interview history.

Identify:
- topics already covered
- questions already asked
- candidate strengths
- candidate weaknesses
- important unanswered gaps
- useful information for selecting the next question

TASK:
{query}

HISTORY:
{_safe_json(history)}
"""

    return _text(
        invoke_llm(
            [HumanMessage(content=prompt)],
            temperature=0.1
        )
    )


# ============================================================
# PREPARATION AGENT
# ============================================================

@tool
def preparation_agent(
    resume_evidence: str,
    jd_evidence: str
) -> str:
    """
    Preparation Agent: create the complete personalized
    preparation roadmap.
    """

    prompt = f"""
You are the Interview Preparation Agent.

Create a personalized interview preparation roadmap from
the supplied resume and job-description evidence.

RESUME EVIDENCE:
{resume_evidence}

JOB DESCRIPTION EVIDENCE:
{jd_evidence}

Create:

1. HR Questions — 4
2. Technical Questions — 6
3. Project Questions — 5
4. Job-Specific / System Design Questions — 5

For EVERY question provide:

- Question
- Suggested Answer
- Key Points

RULES:
- Resume/project answers must use only supported candidate evidence.
- Do not invent projects, technologies, employers, metrics or results.
- General technical answers may use general engineering knowledge.
- Clearly separate candidate-specific answers from general answers.
- Make questions relevant to the uploaded JD.
- Return clean Markdown only.
"""

    return _text(
        invoke_llm(
            [HumanMessage(content=prompt)],
            temperature=0.2
        )
    )


# ============================================================
# SPECIALIZED QUESTION AGENTS
# ============================================================

def _specialist(
    label: str,
    focus: str,
    question_task: str,
    context: str = ""
) -> str:

    prompt = f"""
You are the {label}.

Your job is to generate ONE interview question for the candidate.

FOCUS:
{focus}

TASK:
{question_task}

ADDITIONAL CONTEXT:
{context}

RULES:
- Generate exactly ONE question.
- Return ONLY the question text.
- Do not return an answer.
- Do not return key points.
- Do not explain your reasoning.
- Do not mention that you are an AI or an agent.
- Do not invent candidate facts.
- Respect the requested difficulty.
- If this is a follow-up, directly target the weakness or gap.
"""

    return _text(
        invoke_llm(
            [HumanMessage(content=prompt)],
            temperature=0.2
        )
    )


@tool
def hr_agent(
    question: str,
    context: str = ""
) -> str:
    """HR Agent: generate one adaptive behavioral question."""

    return _specialist(
        "HR Agent",
        """behavioral questions, motivation, communication,
        teamwork, ownership and career goals""",
        question,
        context
    )


@tool
def technical_agent(
    question: str,
    context: str = ""
) -> str:
    """Technical Agent: generate one adaptive technical question."""

    return _specialist(
        "Technical Agent",
        """technical depth, programming, databases, data engineering,
        distributed systems and JD-required engineering concepts""",
        question,
        context
    )


@tool
def project_agent(
    question: str,
    context: str = ""
) -> str:
    """Project Agent: generate one adaptive project question."""

    return _specialist(
        "Project Agent",
        """project architecture, implementation, design decisions,
        trade-offs, debugging, technologies and measurable results""",
        question,
        context
    )


@tool
def system_design_agent(
    question: str,
    context: str = ""
) -> str:
    """System Design Agent: generate one adaptive architecture question."""

    return _specialist(
        "System Design Agent",
        """system architecture, scalability, reliability,
        distributed systems, streaming, ETL pipelines,
        data storage and engineering trade-offs""",
        question,
        context
    )


# ============================================================
# ADAPTIVE EVALUATOR + COACH AGENT
# ============================================================

@tool
def evaluator_coach_agent(
    question: str,
    answer: str,
    session_id: str
) -> str:
    """
    Evaluate the candidate answer and decide how the next
    interview question should adapt.
    """

    history = get_history(session_id)

    prompt = f"""
You are the Evaluator + Adaptive Interview Coach Agent.

Your job is to evaluate the candidate's answer and decide
what should happen next in the interview.

CURRENT QUESTION:
{question}

CANDIDATE ANSWER:
{answer}

INTERVIEW HISTORY:
{_safe_json(history)}

Evaluate:

- overall score from 0 to 10
- relevance from 0 to 10
- technical depth from 0 to 10
- completeness from 0 to 10
- clarity from 0 to 10
- strengths
- weaknesses
- topic
- difficulty
- next action
- next focus
- reason

ADAPTIVE RULES:

1. "easier"
   Use when the candidate demonstrates weak understanding,
   gives an incorrect answer, or says they do not know.

2. "same"
   Use when the candidate gives a reasonable answer but
   should be tested at approximately the same level.

3. "harder"
   Use when the candidate gives a strong and complete answer.

4. "follow_up"
   Use when there is a specific weakness, misconception,
   missing detail or interesting point that should be explored.

5. "new_topic"
   Use when the current topic has been sufficiently covered
   and another topic should be tested.

6. "finish"
   Use only when the interview should end because there
   is no useful next question or the configured interview
   limit has been reached.

DIFFICULTY MUST BE EXACTLY ONE OF:
- beginner
- intermediate
- advanced

ACTION MUST BE EXACTLY ONE OF:
- easier
- same
- harder
- follow_up
- new_topic
- finish

IMPORTANT:
- Do not judge personality or honesty.
- Evaluate only the content and quality of the answer.
- Do not invent candidate facts.
- Return valid JSON only.
- Do not use Markdown.
- Do not use ```json.

RETURN THIS EXACT JSON STRUCTURE:

{{
    "score": 0,
    "relevance": 0,
    "technical_depth": 0,
    "completeness": 0,
    "clarity": 0,
    "strengths": [],
    "weaknesses": [],
    "topic": "",
    "difficulty": "beginner",
    "action": "same",
    "next_focus": "",
    "reason": ""
}}
"""

    response = invoke_llm(
        [HumanMessage(content=prompt)],
        temperature=0.1
    )

    return _clean_json(
        _text(response)
    )


# ============================================================
# LANGGRAPH TOOL REGISTRY
# ============================================================

ORCHESTRATOR_TOOLS = [
    search_resume,
    search_job_description,
    get_interview_history,

    resume_agent,
    jd_agent,
    memory_agent,

    preparation_agent,

    hr_agent,
    technical_agent,
    project_agent,
    system_design_agent,

    evaluator_coach_agent,
]