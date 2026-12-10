"""Step 6b: connect to the LLM directly via Groq."""

from langchain_groq import ChatGroq

from hr_assistant import config
from hr_assistant.logger import get_logger


logger = get_logger(__name__)

PRIMARY_PROVIDER = "@hrpolicy"


def get_gateway_llm() -> ChatGroq:
    """Return a Groq chat model directly."""
    logger.info("Initializing LLM via Groq (model=%s)", config.LLM_MODEL_NAME)
    return ChatGroq(
        api_key=config.GROQ_API_KEY,
        model=config.LLM_MODEL_NAME,
    )
    
