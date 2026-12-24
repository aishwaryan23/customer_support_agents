"""The language models the app can use: Groq, or a demo model that needs no key."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_groq import ChatGroq

GROQ_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")


def groq_model(api_key: str, model: str) -> ChatGroq:
    return ChatGroq(
        api_key=api_key,
        model=model,
        temperature=0,
        reasoning_effort="low",
        timeout=30,
        max_retries=2,
    )


KEYWORDS = {
    "Billing": ("bill", "charge", "invoice", "refund", "pay", "price", "subscription", "money"),
    "Technical": ("error", "crash", "slow", "log in", "login", "password", "install",
                  "connect", "not work", "broken", "update", "app"),
    "Negative": ("angry", "terrible", "worst", "unacceptable", "ridiculous", "frustrat",
                 "useless", "disappointed", "fed up", "third time", "cancel my"),
    "Positive": ("thank", "great", "love", "perfect", "happy"),
}

DEMO_ANSWERS = {
    "technical": "Thanks for your message. Please restart the device or app first and check for "
                 "updates. If the problem stays, tell us which device you use and the exact "
                 "error message, and we will look further.",
    "billing": "Thanks for your message. Please send us the invoice number and the date of the "
               "payment, so that our billing team can check it. Please do not send full card "
               "details.",
    "general": "Thanks for getting in touch. Could you tell us a little more about what you "
               "need, so that we can point you to the right information?",
}


class DemoModel(BaseChatModel):
    """Keyword rules and fixed answers. This is not AI: it only shows how the app works."""

    @property
    def _llm_type(self) -> str:
        return "demo"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        system, query = messages[0].text, messages[-1].text.lower()

        def first_match(labels, default):
            return next((x for x in labels if any(k in query for k in KEYWORDS[x])), default)

        if system.startswith("You sort"):
            text = first_match(("Billing", "Technical"), "General")
        elif system.startswith("You detect"):
            text = first_match(("Negative", "Positive"), "Neutral")
        else:
            text = next(answer for team, answer in DEMO_ANSWERS.items()
                        if f"friendly {team} support" in system)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
