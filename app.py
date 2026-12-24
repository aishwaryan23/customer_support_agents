"""Streamlit interface for the customer support agent. Start with: streamlit run app.py"""

import os
from datetime import datetime

import groq
import streamlit as st
from dotenv import load_dotenv

from agent import run_support_agent
from models import GROQ_MODELS, DemoModel, groq_model

load_dotenv()

EXAMPLES = {
    "Technical": "The app shows error 403 when I log in on my new phone. What can I do?",
    "Billing": "Can I get an invoice for my subscription with my company address on it?",
    "General": "Hello, what are your opening hours over the holidays?",
    "Angry customer": "This is the third time I was charged twice. This is unacceptable!",
}
SENTIMENT_COLORS = {"Positive": "green", "Neutral": "gray", "Negative": "red"}
STEP_NAMES = {
    "categorize": "Sort by topic",
    "analyze_sentiment": "Detect mood",
    "handle_technical": "Technical answer",
    "handle_billing": "Billing answer",
    "handle_general": "General answer",
    "escalate": "Human agent",
}


def workflow_diagram(path: str) -> str:
    """Graphviz drawing of the workflow with the steps of this question highlighted."""
    used = {"categorize", "analyze_sentiment", path}
    lines = ["digraph {", 'rankdir=LR; bgcolor="transparent"; nodesep=0.15;',
             'node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=12];']
    for step, name in STEP_NAMES.items():
        fill, text = ("#1F5FBF", "white") if step in used else ("#E8EBF0", "#5A6472")
        lines.append(f'{step} [label="{name}" fillcolor="{fill}" color="{fill}" fontcolor="{text}"];')
    edges = [("categorize", "analyze_sentiment")]
    edges += [("analyze_sentiment", step) for step in list(STEP_NAMES)[2:]]
    for start, end in edges:
        style = 'color="#1F5FBF" penwidth=2' if end in used else 'color="#B4BCC8"'
        lines.append(f"{start} -> {end} [{style}];")
    return "\n".join(lines + ["}"])


def show_labels(ticket: dict) -> None:
    st.markdown(
        f":blue-badge[{ticket['category']}] "
        f":{SENTIMENT_COLORS[ticket['sentiment']]}-badge[{ticket['sentiment']}] "
        + (":orange-badge[Demo]" if ticket["demo"] else "")
    )


def process(query: str, llm, demo: bool) -> None:
    """Run the agent and store the result, or show what went wrong."""
    try:
        with st.spinner("Reading the message..."):
            result = run_support_agent(query, llm)
    except groq.AuthenticationError:
        st.error("Groq did not accept this API key. Please check it in the sidebar.")
    except groq.RateLimitError:
        st.error("The Groq limit is reached. Please wait a minute and try again.")
    except groq.APIConnectionError:
        st.error("Groq could not be reached. Please check your internet connection.")
    except groq.APIStatusError as error:
        st.error(f"Groq returned an error (code {error.status_code}). "
                 "Try the other model in the sidebar.")
    else:
        number = len(st.session_state.tickets) + 1
        st.session_state.tickets.append({
            **result, "number": number, "demo": demo, "human_reply": None,
            "time": datetime.now().strftime("%H:%M"),
        })


def use_example(text: str) -> None:
    st.session_state.query = text


def save_human_reply(ticket: dict, key: str) -> None:
    ticket["human_reply"] = st.session_state[key].strip() or None


st.set_page_config(page_title="Customer Support Agent", page_icon="💬", layout="centered")
st.session_state.setdefault("tickets", [])
st.session_state.setdefault("query", "")
tickets = st.session_state.tickets

with st.sidebar:
    st.header("Settings")
    env_key = os.getenv("GROQ_API_KEY", "").strip()
    if env_key:
        st.success("Groq API key loaded.")
        api_key = env_key
    else:
        api_key = st.text_input("Groq API key", type="password",
                                help="Only used in this session. It is not saved.").strip()
        st.caption("Create a key at [console.groq.com](https://console.groq.com/keys).")
    model_name = st.selectbox("Language model", GROQ_MODELS, disabled=not api_key)

demo = not api_key
llm = DemoModel() if demo else groq_model(api_key, model_name)

st.title("Customer Support Agent")
st.write("Sorts a customer message by topic, detects the mood and drafts a reply. "
         "Unhappy customers go to a human.")
if demo:
    st.warning("Demo mode: simple keyword rules and fixed answers, no AI. "
               "Add a Groq API key in the sidebar for real AI replies.")

waiting = [t for t in tickets if t["path"] == "escalate" and not t["human_reply"]]
# Tab names stay fixed: a changing name would reset the open tab.
ask_tab, human_tab, history_tab = st.tabs(["New message", "Human agent", "History"])

with ask_tab:
    st.caption("Try an example:")
    for column, (name, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
        column.button(name, on_click=use_example, args=(text,), width="stretch")
    with st.form("message", border=False):
        query = st.text_area("Customer message", key="query", height=110, max_chars=2000)
        submitted = st.form_submit_button("Process message", type="primary")
    if submitted:
        if query.strip():
            before = len(tickets)
            process(query.strip(), llm, demo)
            if len(tickets) > before:
                st.rerun()
        else:
            st.warning("Please enter a message first.")
    elif tickets:
        latest = tickets[-1]
        st.divider()
        st.subheader(f"Result for message #{latest['number']}")
        st.caption(latest["query"])
        topic, mood, path = st.columns(3)
        topic.metric("Topic", latest["category"])
        mood.metric("Mood", latest["sentiment"])
        path.metric("Next step", "Human agent" if latest["path"] == "escalate" else "Draft reply")
        with st.container(border=True):
            st.markdown("**Message to the customer**")
            st.write(latest["response"])
        if latest["path"] == "escalate":
            st.info("This message is now in the Human agent tab.")
        st.graphviz_chart(workflow_diagram(latest["path"]), width="stretch")

with human_tab:
    st.write(f"**{len(waiting)}** waiting for a personal reply")
    for ticket in waiting:
        with st.container(border=True):
            st.markdown(f"**#{ticket['number']}** at {ticket['time']}")
            show_labels(ticket)
            st.write(ticket["query"])
            key = f"reply_{ticket['number']}"
            with st.form(f"form_{ticket['number']}", border=False):
                st.text_area("Your reply", key=key)
                st.form_submit_button("Save reply and close", on_click=save_human_reply,
                                      args=(ticket, key))

with history_tab:
    if not tickets:
        st.write("No messages yet.")
    for ticket in reversed(tickets):
        with st.expander(f"#{ticket['number']} at {ticket['time']}: {ticket['query'][:70]}"):
            show_labels(ticket)
            st.write(ticket["query"])
            st.markdown("**Message to the customer**")
            st.write(ticket["response"])
            if ticket["human_reply"]:
                st.markdown("**Reply from the human agent**")
                st.write(ticket["human_reply"])
    if tickets:
        st.caption("Messages are kept until you close or reload the page.")
