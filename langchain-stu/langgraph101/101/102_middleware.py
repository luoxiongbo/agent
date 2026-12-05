"""
中间件：
    1. 动态 Prompt（@dynamic_prompt）：根据用户角色（专家、初学者）切换 system prompt。
    2. 请求日志（RequestLoggerMiddleware）：before_model 记消息数量；wrap_model_call 记模型和可用工具数，再调用 handler(request)；after_model 看模型是请求工具还是直接给答案。
    3. 危险操作检测（SafetyMiddleware）：在 after_model 检查工具名是否包含 delete，命中就打印告警。它只报警，不拦截；真正暂停并等人工审批的是工具内部的 interrupt()。
    4. wrap_tool_call 和重试只在概念上提到，没有完整示例。想看懂中间件怎么插进 Agent 循环，重点读第 2 个例子。
"""

import argparse
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict
from uuid import uuid4

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    dynamic_prompt,
)
from langchain.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.models import model


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """
    Simulate sending an email after approval.
    """
    approval = interrupt({
        "action": "send_email",
        "to": to,
        "subject": subject,
        "body": body,
        "message": "Approve sending this simulated email?",
    })
    if approval.get("approved"):
        return f"Email sent to {to} with subject {subject!r} (simulation)."
    return "Email cancelled by reviewer."


def part1() -> None:
    """演示同一个 Agent 在独立线程中的批准和拒绝流程。"""
    agent = create_agent(
        model=model,
        tools=[send_email],
        system_prompt="Use send_email when asked to send an email.",
        checkpointer=MemorySaver(),
    )
    examples = (
        ("Send an email to alice@example.com: subject 'Meeting Tomorrow', body 'Let’s meet at 3pm.'", True),
        ("Send an email to bob@example.com: subject 'Hello', body 'Hello!'", False),
    )
    for message, approved in examples:
        config = {"configurable": {"thread_id": str(uuid4())}}
        result = agent.invoke({"messages": [HumanMessage(content=message)]}, config=config)
        if pending := result.get("__interrupt__"):
            print(f"⌛️Paused for approval: {pending[0].value}")
            result = agent.invoke(Command(resume={"approved": approved}), config=config)
        else:
            print("🈚️Agent completed without an approval request.")
        print(result["messages"][-1].content)


@tool
def send_email_v2(to: str, subject: str, body: str) -> str:
    """Simulate sending an email with support for editing it during review."""
    decision = interrupt({
        "action": "send_email",
        "to": to,
        "subject": subject,
        "body": body,
        "message": "Review the simulated email and choose approve, reject, or edit.",
    })
    match decision.get("type"):
        case "approve":
            return f"Email sent to {to} with subject {subject!r} (simulation)."
        case "reject":
            return "Email cancelled by reviewer."
        case "edit":
            to = decision.get("to", to)
            subject = decision.get("subject", subject)
            body = decision.get("body", body)
            return f"Edited email sent (simulation)\nTo: {to}\nSubject: {subject}\nBody: {body}"
        case _:
            return "Email cancelled because the review decision was unrecognized."


def part2() -> None:
    """演示人工审核时修改邮件参数。"""
    agent = create_agent(
        model=model,
        tools=[send_email_v2],
        system_prompt="Use send_email_v2 when asked to send an email.",
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="Send a meeting reminder to team@example.com.")]},
        config=config,
    )
    if pending := result.get("__interrupt__"):
        print(f"⌛️Paused for review: {pending[0].value}")
        result = agent.invoke(
            Command(resume={
                "type": "edit",
                "subject": "URGENT: Meeting at 2pm",
                "body": "Please join the meeting at 2pm today.",
            }),
            config=config,
        )
    else:
        print("🈚️Agent completed without a review request.")
    print(result["messages"][-1].content)


class Context(TypedDict):
    user_role: str


@dynamic_prompt
def dynamic_prompt_middleware(request: ModelRequest[Context]) -> str:
    role = (request.runtime.context or {}).get("user_role")
    if role == "expert":
        return "Answer an expert with technical detail and relevant code examples."
    if role == "beginner":
        return "Answer a beginner using plain language and a simple example."
    return "Explain programming concepts clearly."


@tool
def explain_concept(concept: str) -> str:
    """Look up a short definition for async programming or recursion."""
    explanations = {
        "async": "Asynchronous code can let other work run while it waits for an operation.",
        "recursion": "Recursion solves a problem by calling the same function on a smaller input.",
    }
    return explanations.get(concept.strip().lower(), "No definition is available for that concept.")


class RequestLoggerMiddleware(AgentMiddleware):
    def before_model(self, state: AgentState, runtime: Runtime) -> None:
        print(f"[BEFORE MODEL] Messages: {len(state['messages'])}")

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        model_name = getattr(request.model, "model_name", type(request.model).__name__)
        print(f"[MODEL REQUEST] Model: {model_name}, tools available: {len(request.tools)}")
        return handler(request)

    def after_model(self, state: AgentState, runtime: Runtime) -> None:
        message = state["messages"][-1]
        if isinstance(message, AIMessage) and message.tool_calls:
            print(f"[AFTER MODEL] Tool calls requested: {len(message.tool_calls)}")
        else:
            print("[AFTER MODEL] Model provided its final response.")


def part3() -> None:
    """演示动态 system prompt 和模型调用日志。"""
    agent_with_prompt = create_agent(
        model=model,
        tools=[explain_concept],
        middleware=[dynamic_prompt_middleware],
        context_schema=Context,
    )
    for role in ("expert", "beginner"):
        print(f"\nUser role: {role}")
        result = agent_with_prompt.invoke(
            {"messages": [HumanMessage(content="Explain async programming.")]},
            context={"user_role": role},
        )
        print(result["messages"][-1].content)

    agent = create_agent(
        model=model,
        tools=[explain_concept],
        system_prompt="Use explain_concept to look up the concept before explaining it.",
        middleware=[RequestLoggerMiddleware()],
    )
    result = agent.invoke({"messages": [HumanMessage(content="Explain recursion.")]})
    print(result["messages"][-1].content)


@tool
def delete_database(database_name: str) -> str:
    """Simulate deleting a database after explicit confirmation."""
    decision = interrupt({
        "action": "delete_database",
        "database_name": database_name,
        "warning": "In a real system, deletion would permanently remove the database.",
        "message": "Confirm the simulated deletion?",
    })
    if decision.get("confirmed"):
        return f"Database {database_name!r} deleted (simulation)."
    return "Database deletion cancelled."


class SafetyMiddleware(AgentMiddleware):
    def after_model(self, state: AgentState, runtime: Runtime) -> None:
        message = state["messages"][-1]
        if isinstance(message, AIMessage):
            for tool_call in message.tool_calls:
                if "delete" in tool_call["name"].lower():
                    print(f"🔐[SAFETY] Review {tool_call['name']}: {tool_call['args']}")


def part4() -> None:
    """演示中间件发出告警后，工具暂停等待人工审批。"""
    agent = create_agent(
        model=model,
        tools=[delete_database],
        system_prompt="Use delete_database when asked to simulate deleting a database.",
        middleware=[SafetyMiddleware()],
        checkpointer=MemorySaver(),
    )
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = agent.invoke(
        {"messages": [HumanMessage(content="Simulate deleting the production_db database.")]},
        config=config,
    )
    if pending := result.get("__interrupt__"):
        print(f"🤚Human approval required: {pending[0].value}")
    else:
        print(result["messages"][-1].content)


if __name__ == "__main__":
    # part1()
    # part2()
    # part3()
    part4()
