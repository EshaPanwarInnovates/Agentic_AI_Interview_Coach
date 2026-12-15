from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool

from backend.llm import invoke_llm
from backend.agents import ORCHESTRATOR_TOOLS



from .final_feedback import final_feedback_node
# ============================================================
# LANGGRAPH STATE
# ============================================================

class AgentState(TypedDict, total=False):
    messages: Annotated[list[BaseMessage], add_messages]

    session_id: str
    mode: str
    task: str

    call_count: int
    max_tool_rounds: int

    trace: list[dict]


# ============================================================
# ORCHESTRATOR SYSTEM PROMPT
# ============================================================

ORCHESTRATOR_SYSTEM = """
You are the Orchestrator Agent for an Agentic AI Interview Coach.

You are the decision-making brain of the system.

You DO NOT directly implement the interview logic.
Instead, you decide which available tool should be used.

The application uses LangGraph to execute your tool decisions.


============================================================
GENERAL RULES
============================================================

1. Never invent resume or JD facts.

2. Use RAG tools whenever candidate-specific resume or
   job-description information is required.

3. Use interview history when previous interview turns
   are relevant.

4. Do not expose internal reasoning or tool calls
   to the candidate.

5. Return a clean user-facing answer after the required
   tool has completed.

6. For actual interview questions, return ONLY the question.


============================================================
PREPARATION MODE
============================================================

For PREPARATION:

1. Call search_resume to retrieve important candidate evidence.

2. Call search_job_description to retrieve important JD evidence.

3. After both are available, call preparation_agent ONCE.

4. Do NOT separately call the HR, Technical, Project or
   System Design tools during preparation.

5. preparation_agent creates the complete preparation roadmap.


============================================================
START INTERVIEW
============================================================

For START INTERVIEW:

1. Use interview history if useful.

2. Select ONE question tool.

3. The normal opening should be an HR question.

4. If the context/history suggests otherwise, choose another
   question tool.

5. Call exactly ONE question tool.

6. Return ONLY the generated question.


============================================================
ADAPTIVE INTERVIEW TURN
============================================================

For an INTERVIEW TURN:

The answer has ALREADY been evaluated by the Evaluator + Coach
Agent. Its result is included in the task as EVALUATOR RESULT:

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

Do NOT evaluate the answer again.


STEP 1:
Read the evaluator result.

The evaluator's action determines the next strategy:

- easier → simplify the concept
- same → maintain approximately the same difficulty
- harder → increase conceptual/design depth
- follow_up → directly target the weakness
- new_topic → move to an uncovered relevant topic


STEP 2:
Dynamically select ONE question tool:

- hr_tool
- technical_tool
- project_tool
- system_design_tool


The choice MUST depend on:

- current topic
- difficulty
- weaknesses
- next_focus
- reason
- topics already covered
- interview history
- resume/JD context when relevant


STEP 3:
Call exactly ONE question tool.

Pass it enough context to generate the correct adaptive question.


STEP 4:
Return ONLY the generated question.

Do NOT return:

- evaluator JSON
- suggested answer
- key points
- tool name
- internal reasoning
- tool information


============================================================
AVAILABLE TOOLS
============================================================

RAG:
- search_resume
- search_job_description

Memory:
- get_interview_history
- memory_tool

Evidence tools:
- resume_tool
- jd_tool

Preparation:
- preparation_agent

Interview question tools:
- hr_tool
- technical_tool
- project_tool
- system_design_tool
"""


# Tool descriptions sent to Gemini. Converting them first hides the
# session_id argument, so Gemini never has to fill it in; LangGraph's
# ToolNode inserts the real session_id when a tool runs.
TOOL_SCHEMAS = [
    convert_to_openai_tool(t)
    for t in ORCHESTRATOR_TOOLS
]


# ============================================================
# ORCHESTRATOR NODE
# ============================================================

def orchestrator(state: AgentState):

    messages = [
        SystemMessage(
            content=ORCHESTRATOR_SYSTEM
        )
    ] + state["messages"]

    # invoke_llm retries when Gemini is busy and can switch to the backup model.
    response = invoke_llm(
        messages,
        temperature=0.2,
        tools=TOOL_SCHEMAS
    )

    count = (
        state.get("call_count", 0)
        + 1
    )

    return {
        "messages": [response],
        "call_count": count
    }


# ============================================================
# ROUTING
# ============================================================

def route_after_orchestrator(
    state: AgentState
):

    last = state["messages"][-1]

    tool_calls = (
        getattr(
            last,
            "tool_calls",
            []
        )
        or []
    )

    if (
        tool_calls
        and
        state.get(
            "call_count",
            0
        )
        < state.get(
            "max_tool_rounds",
            4
        )
    ):
        return "tools"

    return END


# Tools whose output IS the final result: the roadmap, or the next question.
FINAL_RESULT_TOOLS = [
    "preparation_agent",
    "hr_tool",
    "technical_tool",
    "project_tool",
    "system_design_tool",
]


def route_after_tools(
    state: AgentState
):

    last = state["messages"][-1]

    # preparation_agent wrote the roadmap, or a question tool wrote the
    # next question: stop here and use that output directly, so the
    # orchestrator can't summarize it or return an empty reply.
    if (
        getattr(last, "name", "") in FINAL_RESULT_TOOLS
        and getattr(last, "status", "success") != "error"
    ):
        return END

    return "orchestrator"


# ============================================================
# BUILD LANGGRAPH
# ============================================================

def build_graph():

    builder = StateGraph(
        AgentState
    )

    builder.add_node(
        "orchestrator",
        orchestrator
    )

    builder.add_node(
        "tools",
        ToolNode(
            ORCHESTRATOR_TOOLS,
            handle_tool_errors=True
        )
    )

    builder.add_edge(
        START,
        "orchestrator"
    )

    builder.add_conditional_edges(
        "orchestrator",
        route_after_orchestrator,
        {
            "tools": "tools",
            END: END
        }
    )

    builder.add_conditional_edges(
        "tools",
        route_after_tools,
        {
            "orchestrator": "orchestrator",
            END: END
        }
    )

    return builder.compile()


GRAPH = build_graph()


# ============================================================
# PUBLIC INVOKE FUNCTION
# ============================================================

def invoke(
    session_id: str,
    mode: str,
    task: str,
    max_tool_rounds: int = 4
):

    result = GRAPH.invoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": task
                }
            ],

            "session_id": session_id,
            "mode": mode,
            "task": task,

            "call_count": 0,
            "max_tool_rounds": max_tool_rounds
        }
    )

    # --------------------------------------------------------
    # Find final AI text
    # --------------------------------------------------------

    final_text = ""

    for message in reversed(
        result.get("messages", [])
    ):

        if (
            getattr(
                message,
                "type",
                ""
            ) == "ai"
            and
            getattr(
                message,
                "content",
                ""
            )
        ):

            content = getattr(
                message,
                "content"
            )

            if isinstance(
                content,
                str
            ):
                final_text = content.strip()
            else:
                parts = []

                if isinstance(
                    content,
                    list
                ):
                    for item in content:
                        if isinstance(
                            item,
                            str
                        ):
                            parts.append(item)

                        elif isinstance(
                            item,
                            dict
                        ):
                            if "text" in item:
                                parts.append(
                                    str(item["text"])
                                )

                final_text = " ".join(
                    parts
                ).strip()

            if final_text:
                break

    # --------------------------------------------------------
    # The result is the output of the last "final result" tool:
    # the roadmap (preparation_agent) or the next question
    # (a question tool). The graph stops right after it,
    # see route_after_tools.
    # --------------------------------------------------------

    for message in result.get("messages", []):

        if (
            getattr(message, "name", "") in FINAL_RESULT_TOOLS
            and getattr(message, "status", "success") != "error"
        ):

            final_text = str(message.content).strip()

    # --------------------------------------------------------
    # Build execution trace
    # --------------------------------------------------------

    trace = []

    for message in result.get(
        "messages",
        []
    ):

        if getattr(
            message,
            "type",
            ""
        ) == "ai":

            for call in (
                getattr(
                    message,
                    "tool_calls",
                    []
                )
                or []
            ):

                trace.append(
                    {
                        "type": "llm_tool_call",
                        "name": call.get(
                            "name"
                        ),
                        "args": call.get(
                            "args",
                            {}
                        )
                    }
                )

        elif getattr(
            message,
            "type",
            ""
        ) == "tool":

            trace.append(
                {
                    "type": "tool_result",
                    "name": getattr(
                        message,
                        "name",
                        "tool"
                    )
                }
            )

    return {
        "text": final_text,
        "trace": trace,
        "messages": result.get(
            "messages",
            []
        )
    }