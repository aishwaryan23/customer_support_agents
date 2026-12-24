# Customer Support Agent with LangGraph, Streamlit and Groq

A web app that reads a customer message, sorts it by topic, detects the mood and
drafts a reply. Messages from unhappy customers go to a human agent.

![Result page](docs/new-message.png)

## How it works

The LangGraph workflow in `agent.py` has 6 steps and 4 possible paths:

1. **Categorize:** Technical, Billing or General.
2. **Analyze sentiment:** Positive, Neutral or Negative.
3. **Route:** a negative message goes to **escalate**. Any other message goes to the
   **technical**, **billing** or **general** step, which drafts a reply.

The app has three tabs:

- **New message:** enter a message and see topic, mood, reply and the path it took.
- **Human agent:** answer the escalated messages.
- **History:** all messages of the current session.

Without an API key the app runs in **demo mode**, which uses keyword rules and fixed
answers instead of AI. The app never sends anything to a customer.

## Start the app

You need Python 3.10 or newer.

```bash
git clone https://github.com/aishwaryan23/customer_support_agents.git
cd customer_support_agents
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

For real AI replies, create a key at https://console.groq.com/keys. Paste it into the
sidebar, or copy `.env.example` to `.env` and put the key there. Never commit `.env`.

## Language model

The first version used Llama 3.3 70B. Groq shut that model down on 16 August 2026, so the
app now uses `openai/gpt-oss-120b`, one of the replacements that
[Groq recommends](https://console.groq.com/docs/deprecations). The notebook
`Customer_Support_Agent.ipynb` is the original experiment and still names the old model.

## Files

| File | Content |
| --- | --- |
| `app.py` | Streamlit interface |
| `agent.py` | LangGraph workflow and prompts |
| `models.py` | Groq connection and demo model |
| `tests/` | Tests that need no key and no internet |

Run the tests with `pip install -r requirements-dev.txt` and `pytest`.
