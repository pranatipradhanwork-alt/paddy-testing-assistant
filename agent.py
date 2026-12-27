"""The LangGraph agent.

    plan -> confirm -> check  -> (next step) -> finish
         -> search_facts      ->

`plan` turns a message into steps. With GROQ_API_KEY set, an LLM picks the
tools; otherwise simple rules do. `confirm` pauses the graph until the person
agrees with the readings, because a wrong number means a wrong result.
"""
import os
import re
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from checker import LIMITS, check_paddy
from facts import NO_ANSWER, OUT_OF_SCOPE
from readings import describe, explain, read_message
from search import SAME_QUESTION, get_search
from tracing import step, trace
from writer import source_of, write_answer

ASK_SAMPLE = "Please also tell me the sample weight, for example: organic 0.3 g of 20 g."
YES = re.compile(r"^\s*(yes|y|yeah|yep|ok|okay|correct|right|confirm)\b[\s.!]*$", re.I)
NO = re.compile(r"^\s*(no|n|nope|wrong|cancel)\b[\s.!]*$", re.I)
QUESTION = re.compile(r"\?|\b(what|why|how|which|who|where|when|can i|should i|do you|does|explain|tell)\b", re.I)
FOLLOW_UP = re.compile(r"^\s*(and|what about|how about)\b", re.I)
TOOLS = {"check": "check the readings", "search": "search the facts", "say": "reply directly"}


class State(TypedDict, total=False):
    message: str
    question: str        # the last question, for follow-ups such as "and organic?"
    readings: dict       # confirmed readings of the current sample
    new: dict            # readings waiting to be confirmed
    grade: str
    steps: list
    replies: list
    sources: list


def plan_with_rules(message):
    readings, missing_sample = read_message(message)
    steps = []
    if readings:
        steps.append(("check", readings))
    if missing_sample:
        steps.append(("say", ASK_SAMPLE))
    if not steps or QUESTION.search(message):
        steps.append(("search", message))
    return steps


def plan_with_llm(message, history):
    """Let an LLM choose the tools. Falls back to the rules if anything is off."""
    from langchain_core.tools import tool
    from langchain_groq import ChatGroq

    @tool
    def check_sample(readings: dict[str, float]) -> str:
        """Compare the farmer's own test readings, in percent, with the limits. Allowed names:
        moisture, inorganic, organic, damaged_total, immature, admixture."""

    @tool
    def search_facts(question: str) -> str:
        """Answer a question about limits, sampling, sorting, the moisture meter or anything else."""

    llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-20b"), temperature=0, timeout=15, max_retries=1)
    reply = llm.bind_tools([check_sample, search_facts], tool_choice="any").invoke([
        ("system", "Choose tools for a paddy testing assistant. Use check_sample only when the person states "
                   "their own readings. Never invent or convert a number. Rewrite a follow-up as a full question."),
        ("human", f"Previous question: {history or 'none'}\nMessage: {message}"),
    ])
    said = {float(n) for n in re.findall(r"\d+(?:\.\d+)?", message)}
    steps = []
    for call in reply.tool_calls:
        if call["name"] == "check_sample":
            readings = call["args"].get("readings") or {}
            if not readings or set(readings) - set(LIMITS) or {float(v) for v in readings.values()} - said:
                return plan_with_rules(message)
            steps.append(("check", readings))
        else:
            steps.append(("search", call["args"]["question"]))
    return steps or plan_with_rules(message)


def plan(state):
    message, last = state["message"], state.get("question")
    with step("Plan") as s:
        if re.search(r"\b(new|next|another) sample\b", message, re.I):
            s["detail"] = "Start a new sample"
            return {"readings": {}, "steps": [("say", "Okay, a new sample. Tell me the readings.")],
                    "replies": [], "sources": []}
        planner = "rules"
        # Grams must be converted by our own code, so those messages never go to the LLM.
        if os.getenv("GROQ_API_KEY") and not re.search(r"\d\s*(g|gm|grams?)\b", message, re.I):
            try:
                steps, planner = plan_with_llm(message, last), "LLM"
            except Exception as error:  # no network, quota used up, bad reply
                steps, planner = plan_with_rules(message), f"rules, because the LLM failed: {type(error).__name__}"
        else:
            steps = plan_with_rules(message)
            if last and FOLLOW_UP.search(message):
                steps = [(k, f"{last} {v}" if k == "search" else v) for k, v in steps]
        s["detail"] = f"Next: {', then '.join(TOOLS[k] for k, _ in steps)} (chosen by {planner})"
    return {"steps": steps, "replies": [], "sources": []}


def route(state):
    return {"check": "confirm", "search": "search_facts", "say": "say"}[state["steps"][0][0]] if state["steps"] else END


def confirm(state):
    new = state["steps"][0][1]
    if any(not 0 <= value <= 100 for value in new.values()):
        return {"new": {}, "replies": state["replies"] + ["A percentage must be between 0 and 100. Please check the number."]}
    agreed = interrupt(f"I read: {describe(new)}. Is that right? (yes / no)")
    if not agreed:
        return {"new": {}, "replies": state["replies"] + ["Okay, I did not use those numbers. Please type them again."]}
    return {"new": new}


def check(state):
    rest = state["steps"][1:]
    if not state["new"]:
        return {"steps": rest}
    readings = {**state.get("readings", {}), **state["new"]}
    try:
        with step("Check the limits", f"{len(readings)} of {len(LIMITS)} sections, exact arithmetic, no AI"):
            reply = explain(check_paddy(readings, state.get("grade", "A")))
    except ValueError as error:
        return {"steps": rest, "new": {}, "replies": state["replies"] + [f"Please check the numbers: {error}."]}
    return {"steps": rest, "new": {}, "readings": readings, "replies": state["replies"] + [reply]}


def search_facts(state):
    question, rest = state["steps"][0][1], state["steps"][1:]
    search = get_search()
    with step("Topic check") as s:
        scope, known, outside = search.scope(question)
        s["detail"] = {"in": "About paddy testing", "out": "Closer to a topic we do not cover",
                       "unknown": "Nothing similar enough in the facts"}[scope]
        s["detail"] += f" (testing {known:.2f}, other topics {outside:.2f})"
    if scope != "in":
        reply = OUT_OF_SCOPE if scope == "out" else NO_ANSWER
        return {"steps": rest, "replies": state["replies"] + [reply]}
    with step("Search") as s:
        facts = [fact for fact, _ in search.search(question)]
        s["detail"] = "Best facts: " + "; ".join(f["title"] for f in facts)
    # Skip the model for a question we already have. It also never saw the facts added after
    # training, so those are shown as written when both searches agree on the same fact.
    nearest, similarity = search.nearest_question(question)
    ready = similarity >= SAME_QUESTION or (nearest["id"] == facts[0]["id"] and nearest.get("added_after_training"))
    if ready:
        with step("Use the stored answer", f"{nearest['title']}, word for word"):
            answer, facts = nearest["answer"], [nearest]
    else:
        # Facts the model was not trained on confuse it, so it only gets the ones it knows.
        facts = [f for f, _ in search.search(question, k=6) if not f.get("added_after_training")][:3]
        answer, _ = write_answer(question, facts)
    source = source_of(answer, facts)
    sources = [] if answer in (NO_ANSWER, OUT_OF_SCOPE) else [
        {"title": source["title"], "status": source["status"]}]
    return {"steps": rest, "question": question, "replies": state["replies"] + [answer],
            "sources": state["sources"] + sources}


def say(state):
    return {"steps": state["steps"][1:], "replies": state["replies"] + [state["steps"][0][1]]}


def build_agent():
    graph = StateGraph(State)
    for node in (plan, confirm, check, search_facts, say):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "plan")
    graph.add_edge("confirm", "check")
    for node in ("plan", "check", "search_facts", "say"):
        graph.add_conditional_edges(node, route, ["confirm", "search_facts", "say", END])
    return graph.compile(checkpointer=MemorySaver())


class Assistant:
    def __init__(self):
        self.graph = build_agent()

    def chat(self, thread, message, grade="A"):
        """Return {"reply", "sources", "waiting", "steps"}; waiting means it needs a yes or no."""
        with trace() as steps:
            answer = self._chat(thread, message, grade)
            if answer["waiting"]:
                with step("Pause", "Wait for the person to agree with the numbers"):
                    pass
        return {**answer, "steps": steps}

    def _chat(self, thread, message, grade):
        config = {"configurable": {"thread_id": thread}}
        pending = self.graph.get_state(config).next
        if pending and YES.match(message):
            with step("Confirm", "The person said yes"):
                pass
            return self._answer(self.graph.invoke(Command(resume=True), config))
        if pending:
            result = self.graph.invoke(Command(resume=False), config)
            if NO.match(message):
                return self._answer(result)
        return self._answer(self.graph.invoke({"message": message, "grade": grade}, config))

    @staticmethod
    def _answer(state):
        if state.get("__interrupt__"):
            return {"reply": state["__interrupt__"][0].value, "sources": [], "waiting": True}
        return {"reply": "\n\n".join(state["replies"]), "sources": state["sources"], "waiting": False}


if __name__ == "__main__":
    assistant = Assistant()
    print("Paddy testing assistant. Press Ctrl+C to stop.")
    while True:
        print(assistant.chat("terminal", input("\nyou: "))["reply"])
