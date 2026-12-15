import requests
import streamlit as st

API = "http://127.0.0.1:8000"

st.set_page_config(page_title="Agentic AI Interview Coach", page_icon="🤖", layout="wide")
st.title("🤖 Agentic AI Interview Coach")
st.caption("LangGraph + Gemini + orchestrator agent + question tools + hybrid RAG + adaptive interview")

DEFAULTS = {
    "session_id": None,
    "roadmap": None,
    "question": None,
    "messages": [],
    "trace": [],
    "done": False,     # True when the interview has ended
    "report": None,    # final feedback report
}
for key, default in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = default


def show_error(resp):
    try:
        detail = resp.json().get("detail", resp.text)
    except Exception:
        detail = resp.text
    st.error(detail)


def show_final_report(report):
    st.subheader("📊 Your Interview Feedback")
    st.metric("Overall score", f"{report.get('overall_score', 0)}/10")

    st.markdown("**💪 Strongest areas**")
    for item in report.get("strongest_areas", []):
        st.markdown(f"- {item}")

    st.markdown("**🎯 Recurring weaknesses**")
    for item in report.get("recurring_weaknesses", []):
        st.markdown(f"- {item}")

    st.markdown("**🗺️ Improvement plan**")
    for step in report.get("personalized_improvement_plan", []):
        st.markdown(f"- **{step.get('priority', '')}** · {step.get('area', '')}: {step.get('action', '')}")


if not st.session_state.session_id:
    st.subheader("1. Upload Resume and Job Description")
    resume = st.file_uploader("Resume PDF", type=["pdf"])
    jd = st.file_uploader("Job Description PDF", type=["pdf"])
    if st.button("✨ Analyze & Prepare Interview", type="primary", disabled=not (resume and jd)):
        with st.spinner("Building RAG indexes and running the preparation agent..."):
            try:
                r = requests.post(
                    API + "/prepare",
                    files={
                        "resume": (resume.name, resume.getvalue(), "application/pdf"),
                        "jd": (jd.name, jd.getvalue(), "application/pdf"),
                    },
                    timeout=300,
                )
                if not r.ok:
                    show_error(r)
                else:
                    data = r.json()
                    st.session_state.session_id = data["session_id"]
                    st.session_state.roadmap = data["roadmap"]
                    st.session_state.trace = data.get("trace", [])
                    st.rerun()
            except requests.RequestException as e:
                st.error(f"Backend connection error: {e}")
else:
    st.success("Preparation complete.")
    if st.session_state.roadmap:
        st.subheader("📚 Interview Preparation Roadmap")
        st.markdown(st.session_state.roadmap)

    with st.expander("🧠 Agent Trace"):
        for item in st.session_state.trace:
            st.write(item)

    if st.session_state.done:
        # Interview over: show the final feedback report
        st.success("🎉 Interview complete!")
        if st.session_state.report is None:
            with st.spinner("Preparing your final feedback..."):
                try:
                    r = requests.get(API + f"/interview/{st.session_state.session_id}/report", timeout=300)
                    if r.ok:
                        st.session_state.report = r.json()
                    else:
                        show_error(r)
                except requests.RequestException as e:
                    st.error(f"Backend connection error: {e}")
        if st.session_state.report:
            show_final_report(st.session_state.report)

    elif not st.session_state.question:
        if st.button("🎤 Start Mock Interview", type="primary"):
            with st.spinner("Orchestrator is selecting the first question..."):
                try:
                    r = requests.post(
                        API + "/interview/start",
                        params={"session_id": st.session_state.session_id},
                        timeout=300,
                    )
                    if not r.ok:
                        show_error(r)
                    else:
                        data = r.json()
                        st.session_state.question = data["question"]
                        st.session_state.trace = data.get("trace", [])
                        st.session_state.messages = []
                        st.rerun()
                except requests.RequestException as e:
                    st.error(f"Backend connection error: {e}")
    else:
        st.subheader("🎤 Live Interview")
        for role, text in st.session_state.messages:
            with st.chat_message(role):
                st.write(text)

        with st.chat_message("assistant"):
            st.write(st.session_state.question)

        answer = st.chat_input("Type your answer...")
        if answer:
            st.session_state.messages.append(("assistant", st.session_state.question))
            st.session_state.messages.append(("user", answer))
            with st.spinner("Evaluator + Coach Agent are deciding what happens next..."):
                try:
                    r = requests.post(
                        API + "/interview/turn",
                        json={"session_id": st.session_state.session_id, "answer": answer},
                        timeout=300,
                    )
                    if not r.ok:
                        show_error(r)
                    else:
                        data = r.json()
                        st.session_state.trace = data.get("trace", [])
                        if data["status"] == "complete":
                            st.session_state.question = None
                            st.session_state.done = True
                        else:
                            st.session_state.question = data["question"]
                        st.rerun()
                except requests.RequestException as e:
                    st.error(f"Backend connection error: {e}")

        if st.session_state.messages and st.button("⏹ End interview & get feedback"):
            st.session_state.question = None
            st.session_state.done = True
            st.rerun()

    if st.button("🔄 Start Over"):
        try:
            requests.post(API + "/reset/" + st.session_state.session_id, timeout=10)
        except requests.RequestException:
            pass
        st.session_state.session_id = None
        st.session_state.roadmap = None
        st.session_state.question = None
        st.session_state.messages = []
        st.session_state.trace = []
        st.session_state.done = False
        st.session_state.report = None
        st.rerun()
