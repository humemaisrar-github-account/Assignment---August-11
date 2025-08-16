
# library_agent.py
import asyncio
from typing import Optional, Dict
from pydantic import BaseModel
from main import config 
from agents import (
    Agent,
    Runner,
    RunConfig,
    function_tool,
    input_guardrail,
    RunContextWrapper,
    ModelSettings,
)

# STEP 1: User Context Model
class UserContext(BaseModel):
    name: str
    member_id: Optional[str] = None


# STEP 2: Book Database
book_db: Dict[str, int] = {
    "harry potter": 5,
    "lord of the rings": 2,
    "python programming": 0,
}


# STEP 3: Guardrail Agent
guardrail_agent = Agent(
    name="guardrail_agent",
    instructions="Only answer YES if the query is about library (books, availability, timings). Otherwise, answer NO.",
    model_settings=ModelSettings(),
)


# STEP 4: Guardrail Function
@input_guardrail
async def library_guardrail(ctx: RunContextWrapper, query: str) -> bool:
    result = await guardrail_agent.run(query, run_config=config)
    return "YES" in result.output_text.strip().upper()


# STEP 5: Member Check Function
def is_valid_member(ctx: RunContextWrapper) -> bool:
    user: UserContext = ctx.user_context
    return bool(user.member_id)


# STEP 6: Tools
@function_tool
def search_book(title: str) -> str:
    """Search if a book exists in the library database."""
    title = title.lower()
    if title in book_db:
        return f"'{title.title()}' is available in our library."
    else:
        return f"'{title.title()}' is not in our library."


@function_tool
def check_availability(ctx: RunContextWrapper, title: str) -> str:
    """Check availability of a book (only for valid members)."""
    if not is_valid_member(ctx):
        return "You must be a registered member to check book availability."
    title = title.lower()
    if title not in book_db:
        return f"'{title.title()}' is not in our library."
    copies = book_db[title]
    return f"'{title.title()}' has {copies} copies available."


@function_tool
def get_library_timings() -> str:
    """Return library timings."""
    return "Our library is open from 9 AM to 6 PM, Monday to Saturday."


# STEP 7: Library Agent
library_agent = Agent(
    name="library_assistant",
    instructions="You are a helpful Library Assistant. Use tools to answer queries.",
    tools=[search_book, check_availability, get_library_timings],
    input_guardrails=[library_guardrail],
    dynamic_instruction=lambda ctx: f"Always greet the user by their name ({ctx.user_context.name}).",
)


# STEP 8: Runner Test
def main():
    user = UserContext(name="Humema", member_id="12345")

    runner = Runner(library_agent, run_config=config(user_context=user, **config))

    queries = [
        "Do you have Harry Potter?",
        "How many copies of Python Programming are available?",
        "What time does the library open?",
        "Tell me a joke.", 
    ]

    for q in queries:
        result = runner.run_sync(q)
        print(f"\nUSER: {q}\nASSISTANT: {result.output_text}")


if __name__ == "__main__":
    main()
