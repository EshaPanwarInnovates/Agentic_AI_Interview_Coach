from typing import Annotated, TypedDict

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from langchain_core.messages import BaseMessage, SystemMessage

from backend.llm import get_llm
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
Instead, you decide which available tool/agent should be used.

The application uses LangGraph to execute your tool decisions.


============================================================
GENERAL RULES
============================================================

1. Never invent resume or JD facts.

2. Use RAG tools whenever candidate-specific resume or
   job-description information is required.

3. Use interview history when previous interview turns
   are relevant.

4. Do not expose internal reasoning, tool calls or agent
   selection to the candidate.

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

4. Do NOT separately call HR, Technical, Project or System
   Design agents during preparation.

5. preparation_agent creates the complete preparation roadmap.


============================================================
START INTERVIEW
============================================================

For START INTERVIEW:

1. Use interview history if useful.

2. Select ONE specialized agent.

3. The normal opening should be an HR question.

4. If the context/history suggests otherwise, choose another
   specialized agent.

5. Call exactly ONE specialized question agent.

6. Return ONLY the generated question.


============================================================
ADAPTIVE INTERVIEW TURN
============================================================

For an INTERVIEW TURN:

STEP 1:
Call evaluator_coach_agent EXACTLY ONCE.

The evaluator returns:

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


STEP 2:
Read the evaluator result.

The evaluator's action determines the next strategy.

Possible actions:

- easier
- same
- harder
- follow_up
- new_topic
- finish


STEP 3:
If action is "finish":

Return exactly:

INTERVIEW_COMPLETE


STEP 4:
Otherwise dynamically select ONE specialized agent:

- hr_agent
- technical_agent
- project_agent
- system_design_agent


The choice MUST depend on:

- current topic
- difficulty
- weaknesses
- next_focus
- reason
- topics already covered
- interview history
- resume/JD context when relevant


STEP 5:
Call exactly ONE specialized question agent.

Pass it enough context to generate the correct adaptive question.

For example:

- easier → simplify the concept
- same → maintain approximately the same difficulty
- harder → increase conceptual/design depth
- follow_up → directly target the weakness
- new_topic → move to an uncovered relevant topic


STEP 6:
Return ONLY the generated question.

Do NOT return:

- evaluator JSON
- suggested answer
- key points
- agent name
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
- memory_agent

Evidence agents:
- resume_agent
- jd_agent

Preparation:
- preparation_agent

Interview question agents:
- hr_agent
- technical_agent
- project_agent
- system_design_agent

Evaluation:
- evaluator_coach_agent
"""


# ============================================================
# ORCHESTRATOR NODE
# ============================================================

def orchestrator(state: AgentState):

    llm = get_llm(
        temperature=0.2
    ).bind_tools(
        ORCHESTRATOR_TOOLS
    )

    messages = [
        SystemMessage(
            content=ORCHESTRATOR_SYSTEM
        )
    ] + state["messages"]

    response = llm.invoke(
        messages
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

    builder.add_edge(
        "tools",
        "orchestrator"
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
