import json

from .llm import invoke_llm
from .memory import get_history


def generate_final_feedback(
    session_id: str,
    resume_context: str = "",
    jd_context: str = "",
):
    """Generate a personalized report from the complete interview history."""

    history = get_history(session_id, limit=100)

    if not history:
        return {
            "overall_score": 0,
            "strongest_areas": ["Not enough interview data"],
            "recurring_weaknesses": ["Not enough interview data"],
            "personalized_improvement_plan": [
                {
                    "priority": "High",
                    "area": "Interview practice",
                    "action": "Complete more interview questions before generating the final report.",
                }
            ],
        }

    interview_data = []

    for turn in history:
        evaluation = turn.get("evaluation", {})

        if isinstance(evaluation, str):
            try:
                evaluation = json.loads(evaluation)
            except Exception:
                evaluation = {"raw_evaluation": evaluation}

        interview_data.append(
            {
                "question": turn.get("question", ""),
                "answer": turn.get("answer", ""),
                "category": turn.get("category", ""),
                "evaluation": evaluation,
            }
        )

    prompt = f"""
You are the Final Interview Performance Coach.

Analyze the COMPLETE interview below.

Do not evaluate only the last answer. Identify patterns across ALL
answers and evaluations.

Give personalized feedback based on:
- repeated strengths
- repeated weaknesses
- technical depth
- completeness
- relevance
- clarity
- communication
- recurring gaps
- areas needing improvement

Resume context:
{resume_context}

Job description context:
{jd_context}

COMPLETE INTERVIEW:
{json.dumps(interview_data, ensure_ascii=False, indent=2)}

Return VALID JSON ONLY with exactly this structure:

{{
  "overall_score": 0,
  "strongest_areas": ["area 1", "area 2", "area 3"],
  "recurring_weaknesses": ["weakness 1", "weakness 2", "weakness 3"],
  "personalized_improvement_plan": [
    {{
      "priority": "High",
      "area": "specific area",
      "action": "specific action"
    }},
    {{
      "priority": "Medium",
      "area": "specific area",
      "action": "specific action"
    }},
    {{
      "priority": "Low",
      "area": "specific area",
      "action": "specific action"
    }}
  ]
}}

Rules:
- overall_score must be from 0 to 10.
- Do not give generic advice.
- Weaknesses must reflect patterns in the interview.
- Improvement actions must directly address those weaknesses.
- Maximum 3 strongest areas, 3 weaknesses, and 3 actions.
- Keep the report concise and practical.
"""

    try:
        response = invoke_llm(prompt)
        content = response.content

        if isinstance(content, list):
            content = "".join(
                item.get("text", str(item))
                if isinstance(item, dict)
                else str(item)
                for item in content
            )

        content = str(content).strip()

        # Keep only the {...} part. This also removes ```json marks
        # and any extra sentence Gemini adds before or after the JSON.
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end > start:
            content = content[start:end + 1]

        report = json.loads(content)

        return {
            "overall_score": report.get("overall_score", 0),
            "strongest_areas": report.get("strongest_areas", []),
            "recurring_weaknesses": report.get("recurring_weaknesses", []),
            "personalized_improvement_plan": report.get(
                "personalized_improvement_plan", []
            ),
        }

    except Exception as e:
        print(f"[Final Feedback] Generation failed: {e}")

        scores = []
        for turn in history:
            evaluation = turn.get("evaluation", {})

            if isinstance(evaluation, str):
                try:
                    evaluation = json.loads(evaluation)
                except Exception:
                    evaluation = {}

            score = evaluation.get("score")
            if isinstance(score, (int, float)):
                scores.append(float(score))

        average_score = round(sum(scores) / len(scores), 1) if scores else 0

        return {
            "overall_score": average_score,
            "strongest_areas": ["Interview participation"],
            "recurring_weaknesses": [
                "Detailed pattern analysis could not be generated."
            ],
            "personalized_improvement_plan": [
                {
                    "priority": "High",
                    "area": "Answer quality",
                    "action": "Review evaluator feedback and practice the recurring weak areas.",
                }
            ],
        }


def final_feedback_node(state):
    session_id = state.get("session_id")

    if not session_id:
        return {
            "final_feedback": {
                "overall_score": 0,
                "strongest_areas": [],
                "recurring_weaknesses": ["Session ID unavailable."],
                "personalized_improvement_plan": [],
            }
        }

    return {
        "final_feedback": generate_final_feedback(
            session_id=session_id,
            resume_context=state.get("resume_context", ""),
            jd_context=state.get("jd_context", ""),
        )
    }