from typing import Annotated, List, TypedDict

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

from app.agent.review_policy import finalize_review, review_requirements


class AgentState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]
    tool_rounds: int
    review_enabled: bool
    review_required: bool
    review_reasons: list[str]
    review_tool_names: list[str]
    review_draft: str
    review_decision: dict
    review_status: str


def build_agent(llm, tools, max_tool_rounds: int = 4, checkpointer=None):
    """保留 LLM 自主选 Tool；通过 LangGraph interrupt 真正暂停与恢复。"""
    bound = llm.bind_tools(tools)

    def assistant(state: AgentState):
        response = bound.invoke(state["messages"])
        has_tool_call = bool(getattr(response, "tool_calls", None))
        return {"messages": [response],
                "tool_rounds": state.get("tool_rounds", 0) + int(has_tool_call)}

    def route_assistant(state: AgentState) -> str:
        last = state["messages"][-1]
        if not getattr(last, "tool_calls", None):
            return "review_gate"
        if state["tool_rounds"] > max_tool_rounds:
            return "limit"
        return "tools"

    def limit_message(state: AgentState):
        # 不把未完成的模型工具调用当成已成功的完整报告。
        return {"messages": [AIMessage(content=
            "本轮工具调用已达到上限，为防止重复调用而停止。可缩小问题范围后重试。")]}

    def review_gate(state: AgentState):
        policy = review_requirements(state["messages"], enabled=state.get("review_enabled", True))
        draft = str(state["messages"][-1].content)
        return {
            "review_required": policy["required"],
            "review_reasons": policy["reasons"],
            "review_tool_names": policy["tools"],
            "review_draft": draft,
        }

    def route_review(state: AgentState):
        return "pause" if state.get("review_required") else "finish"

    def review_pause(state: AgentState):
        # LangGraph checkpoint 保存此处的执行进度，直到外部 Command(resume=...) 恢复。
        payload = {
            "kind": "ethnomed_research_review_v1",
            "draft": state.get("review_draft", ""),
            "reasons": state.get("review_reasons", []),
            "tools": state.get("review_tool_names", []),
        }
        decision = interrupt(payload)
        if not isinstance(decision, dict):
            raise ValueError("人工审核必须返回字典格式")
        return {"review_decision": decision}

    def finish_review(state: AgentState):
        decision = state.get("review_decision") or {}
        outcome = finalize_review(state.get("review_draft", ""), decision)
        return {"review_status": outcome["status"],
                "messages": [AIMessage(content=outcome["final_text"])]}

    graph = StateGraph(AgentState)
    graph.add_node("assistant", assistant)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("limit", limit_message)
    graph.add_node("review_gate", review_gate)
    graph.add_node("review_pause", review_pause)
    graph.add_node("review_finish", finish_review)
    graph.add_edge(START, "assistant")
    graph.add_conditional_edges("assistant", route_assistant,
                                {"tools": "tools", "review_gate": "review_gate", "limit": "limit"})
    graph.add_edge("tools", "assistant")
    graph.add_edge("limit", END)
    graph.add_conditional_edges("review_gate", route_review, {"pause": "review_pause", "finish": END})
    graph.add_edge("review_pause", "review_finish")
    graph.add_edge("review_finish", END)
    return graph.compile(checkpointer=checkpointer)
