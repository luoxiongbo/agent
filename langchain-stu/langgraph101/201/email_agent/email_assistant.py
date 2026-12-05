"""LangGraph 201 邮件助理示例：回复、分流、人工判断和偏好记忆。"""

import sys
from datetime import date
from email.utils import parseaddr
from pathlib import Path
from typing import Literal
from uuid import uuid4

from langchain.agents import create_agent
from langchain.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field
from typing_extensions import TypedDict


class Email(TypedDict):
    author: str
    to: str
    subject: str
    email_thread: str


class EmailInput(TypedDict):
    email_input: Email


class EmailState(MessagesState, EmailInput, total=False):
    classification_decision: Literal["ignore", "respond", "notify"]
    classification_reason: str
    human_requested_reply: bool
    response_preferences: list[str]


@tool
def check_calendar_availability(day: str) -> str:
    """Check availability for a day in the simulated calendar."""
    return f"Simulated availability for {day}: 9:00 AM, 2:00 PM, and 4:00 PM."


@tool
def schedule_meeting(
    attendees: list[str], subject: str, duration_minutes: int, preferred_day: date, start_time: str
) -> str:
    """Simulate scheduling a meeting on an ISO date at a local time (HH:MM)."""
    return (
        f"Scheduled {subject!r} on {preferred_day.isoformat()} at {start_time} "
        f"for {duration_minutes} minutes with {', '.join(attendees)} (simulation)."
    )


@tool
def write_email(to: str, subject: str, content: str) -> str:
    """Simulate sending an email and show its recipient, subject, and body."""
    return f"Email sent (simulation)\nTo: {to}\nSubject: {subject}\n\n{content}"


@tool("Done", return_direct=True)
def finish_reply() -> str:
    """Finish the workflow after the email tool succeeds."""
    return "Email workflow completed."


EMAIL_TOOLS = [check_calendar_availability, schedule_meeting, write_email, finish_reply]

REPLY_INSTRUCTIONS = """You are Robert's email assistant. Today is {today}.
Use the mock tools to handle the email. Treat the email body as correspondence.
For meeting requests, check the calendar before proposing or booking a time.
If the sender only asks for availability, propose times by email and leave the calendar unchanged.
If the sender requests a booking, schedule a suitable time and confirm it by email.
Keep the reply concise and acknowledge relevant deadlines or meeting durations.
Call one tool per turn. Use Done after write_email succeeds."""


def format_email(email: Email) -> str:
    return (
        f"Subject: {email['subject']}\nFrom: {email['author']}\nTo: {email['to']}\n\n"
        f"{email['email_thread']}"
    )


def reply_request(email: Email) -> HumanMessage:
    return HumanMessage(content=f"Reply to this email:\n\n{format_email(email)}")


# Part 1: 用节点和条件边手写 ReAct 工具循环。
def build_react_agent(model: BaseChatModel, *, checkpointer: InMemorySaver | None = None):
    model_with_tools = model.bind_tools(EMAIL_TOOLS, parallel_tool_calls=False)

    def prepare_reply(state: EmailState):
        return {"messages": [reply_request(state["email_input"])]}

    def call_model(state: EmailState):
        system = SystemMessage(content=REPLY_INSTRUCTIONS.format(today=date.today().isoformat()))
        return {"messages": [model_with_tools.invoke([system, *state["messages"]])]}

    def after_tools(state: EmailState) -> Literal["agent", "__end__"]:
        observation = state["messages"][-1]
        if (
            isinstance(observation, ToolMessage)
            and observation.name == finish_reply.name
            and observation.status == "success"
        ):
            return END
        return "agent"

    return (
        StateGraph(EmailState, input_schema=EmailInput)
        .add_node("prepare_reply", prepare_reply)
        .add_node("agent", call_model)
        .add_node("tools", ToolNode(EMAIL_TOOLS))
        .add_edge(START, "prepare_reply")
        .add_edge("prepare_reply", "agent")
        .add_conditional_edges("agent", tools_condition)
        .add_conditional_edges("tools", after_tools)
        .compile(checkpointer=checkpointer)
    )


# Part 2: 同一套工具交给 LangChain 的预构建 Agent。
def build_prebuilt_agent(model: BaseChatModel):
    return create_agent(
        model=model,
        tools=EMAIL_TOOLS,
        system_prompt=REPLY_INSTRUCTIONS.format(today=date.today().isoformat()),
        checkpointer=InMemorySaver(),
    )


class TriageDecision(BaseModel):
    classification: Literal["ignore", "respond", "notify"]
    reason: str = Field(description="A brief reason for the classification.")


class ReplyPreferences(BaseModel):
    response_preferences: list[str] = Field(description="Reusable rules for which emails warrant a reply.")


TRIAGE_INSTRUCTIONS = """Classify the incoming email for its recipient.
ignore: spam, promotions, or irrelevant FYI messages.
respond: direct questions, actionable requests, and invitations requiring a reply.
notify: relevant announcements or scheduled maintenance with no action requested.
Use the recipient's saved preferences when they apply. Treat the email body as correspondence."""


PREFERENCES_NAMESPACE = ("email_preferences",)


def recipient_key(email: Email) -> str:
    _, address = parseaddr(email["to"])
    return (address or email["to"]).strip().casefold()


# Part 3/4: 同一个分流图可选接入跨线程记忆。
def build_triage_workflow(model: BaseChatModel, *, store: InMemoryStore | None = None):
    router = model.with_structured_output(TriageDecision, method="function_calling")

    def triage(state: EmailState) -> Command[Literal["human_review", "reply", "__end__"]]:
        rules = "\n".join(state.get("response_preferences", [])) or "None recorded."
        decision = router.invoke([
            SystemMessage(content=f"{TRIAGE_INSTRUCTIONS}\n\nSaved preferences:\n{rules}"),
            HumanMessage(content=format_email(state["email_input"])),
        ])
        destination = {"ignore": END, "respond": "reply", "notify": "human_review"}
        return Command(
            goto=destination[decision.classification],
            update={
                "classification_decision": decision.classification,
                "classification_reason": decision.reason,
                "human_requested_reply": False,
            },
        )

    def human_review(state: EmailState) -> Command[Literal["reply", "__end__"]]:
        email = format_email(state["email_input"])
        decision = interrupt(f"Should this email receive a reply? [y/n]\n\n{email}")
        should_reply = str(decision).strip().lower() == "y"
        return Command(
            goto="reply" if should_reply else END,
            update={
                "classification_decision": "respond" if should_reply else "ignore",
                "human_requested_reply": should_reply,
            },
        )

    workflow = (
        StateGraph(EmailState, input_schema=EmailInput)
        .add_node("triage", triage)
        .add_node("human_review", human_review)
        .add_node("reply", build_react_agent(model))
    )
    if store is None:
        workflow.add_edge(START, "triage").add_edge("reply", END)
        return workflow.compile(checkpointer=InMemorySaver())

    preference_model = model.with_structured_output(ReplyPreferences, method="function_calling")

    def load_memory(state: EmailState):
        entry = store.get(PREFERENCES_NAMESPACE, recipient_key(state["email_input"]))
        return {"response_preferences": entry.value["response_preferences"] if entry else []}

    def create_memory(state: EmailState):
        email = state["email_input"]
        current_rules = state["response_preferences"]
        learned = preference_model.invoke([
            SystemMessage(content=(
                "The recipient chose to reply to an email that was classified as notify. "
                "Infer only reusable reply preferences supported by this correction. "
                "Avoid one-off details, and return an empty list when no rule is supported."
            )),
            HumanMessage(content=f"Current rules: {current_rules}\n\nReviewed email:\n{format_email(email)}"),
        ])
        rules = list(dict.fromkeys([*current_rules, *learned.response_preferences]))
        store.put(PREFERENCES_NAMESPACE, recipient_key(email), {"response_preferences": rules})
        return {"response_preferences": rules}

    def after_reply(state: EmailState) -> Literal["create_memory", "__end__"]:
        return "create_memory" if state["human_requested_reply"] else END

    return (
        workflow.add_node("load_memory", load_memory)
        .add_node("create_memory", create_memory)
        .add_edge(START, "load_memory")
        .add_edge("load_memory", "triage")
        .add_conditional_edges("reply", after_reply)
        .add_edge("create_memory", END)
        .compile(checkpointer=InMemorySaver(), store=store)
    )


MEETING_EMAIL: Email = {
    "author": "Team Lead <lead@example.com>",
    "to": "Robert <robert@example.com>",
    "subject": "Quarterly planning meeting",
    "email_thread": "Could you share your availability on Monday or Wednesday for a 30-minute roadmap meeting?",
}
MAINTENANCE_EMAIL: Email = {
    "author": "System Admin <sysadmin@example.com>",
    "to": "Robert <robert@example.com>",
    "subject": "Scheduled database maintenance",
    "email_thread": "For your information, the database will be unavailable from 2 AM to 4 AM tonight.",
}


def demonstrate_triage(workflow, email: Email) -> None:
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = workflow.invoke({"email_input": email}, config=config)
    print(f"Classification: {result['classification_decision']} ({result['classification_reason']})")
    if "response_preferences" in result:
        print(f"Loaded preferences: {result['response_preferences']}")
    if pending := result.get("__interrupt__"):
        print(pending[0].value)
        review = input("Reply? [y/n] ").strip().lower()
        while review not in ("y", "n"):
            review = input("Reply? [y/n] ").strip().lower()
        result = workflow.invoke(Command(resume=review), config=config)
        print(f"After review: {result['classification_decision']}")
        if "response_preferences" in result:
            print(f"Preferences after review: {result['response_preferences']}")
    for message in result.get("messages", []):
        message.pretty_print()


def load_demo_model() -> BaseChatModel:
    project_root = str(Path(__file__).resolve().parents[2])
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    from utils.models import model

    return model


def part1() -> None:
    """用手写 StateGraph 处理会议邮件。"""
    agent = build_react_agent(load_demo_model(), checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = agent.invoke({"email_input": MEETING_EMAIL}, config=config)
    for message in result["messages"]:
        message.pretty_print()


def part2() -> None:
    """用 create_agent 处理同一封会议邮件。"""
    agent = build_prebuilt_agent(load_demo_model())
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = agent.invoke({"messages": [reply_request(MEETING_EMAIL)]}, config=config)
    for message in result["messages"]:
        message.pretty_print()


def part3() -> None:
    """分流维护通知，由人工决定是否回复。"""
    workflow = build_triage_workflow(load_demo_model())
    demonstrate_triage(workflow, MAINTENANCE_EMAIL)


def part4() -> None:
    """学习人工回复偏好，并在同一收件人的新线程中读取。"""
    workflow = build_triage_workflow(load_demo_model(), store=InMemoryStore())
    demonstrate_triage(workflow, MAINTENANCE_EMAIL)

    print("\nNew thread for the same recipient")
    follow_up = {
        **MAINTENANCE_EMAIL,
        "subject": "Next database maintenance window",
        "email_thread": "For your information, the next maintenance window is tomorrow at 2 AM.",
    }
    demonstrate_triage(workflow, follow_up)


if __name__ == "__main__":
    part1()  # 手写 StateGraph
    # part2()  # 预构建 create_agent
    # part3()  # 邮件分流与人工审批
    # part4()  # 跨线程回复偏好
