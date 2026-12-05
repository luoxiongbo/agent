import os
import json
import sys
from pathlib import Path
from time import sleep

import requests
from langchain_core.messages import AIMessage, AIMessageChunk
from tavily import TavilyClient
from langchain.agents import create_agent
from langchain.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import MessagesState, StateGraph, START
from langgraph.prebuilt import ToolNode, tools_condition

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from utils.models import model

"""
model -> agent -> graph
"""


# ======================= 工具定义 ==========================================
@tool
def get_weather(latitude: float, longitude: float) -> str:
    """Get current temperature in Fahrenheit and weather code for given coordinates.

    Args:
        latitude: Latitude coordinate
        longitude: Longitude coordinate

    Returns:
        JSON string with temperature_fahrenheit and weather_code (do not include the code in your response, translate it to plain English)
    """
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,weather_code",
        "temperature_unit": "fahrenheit"
    }

    weather = requests.get(url, params=params).json()["current"]
    temperature = weather["temperature_2m"]
    weather_code = weather["weather_code"]
    result = {
        "temperature_fahrenheit": temperature,
        "weather_code": weather_code
    }

    return json.dumps(result)


@tool
def get_attraction(city: str, weather: str) -> str:
    """
    根据城市和天气，使用Tavily Search API搜索并返回优化后的景点推荐。

    Args:
        city:
        weather:

    Returns:
        JSON string with weather and attraction
    """
    # 1. 从环境变量中读取API密钥
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "错误:未配置TAVILY_API_KEY环境变量。"

    # 2. 初始化Tavily客户端
    tavily = TavilyClient(api_key=api_key)

    # 3. 构造一个精确的查询
    query = f"'{city}' 在'{weather}'天气下最值得去的旅游景点推荐及理由"

    try:
        # 4. 调用API，include_answer=True会返回一个综合性的回答
        response = tavily.search(query=query, search_depth="basic", include_answer=True)

        # 5. Tavily返回的结果已经非常干净，可以直接使用
        # response['answer'] 是一个基于所有搜索结果的总结性回答
        if response.get("answer"):
            return response["answer"]

        # 如果没有综合性回答，则格式化原始结果
        formatted_results = []
        for result in response.get("results", []):
            formatted_results.append(f"- {result['title']}: {result['content']}")

        if not formatted_results:
            return "抱歉，没有找到相关的旅游景点推荐。"

        return "根据搜索，为您找到以下信息:\n" + "\n".join(formatted_results)

    except Exception as e:
        return f"错误:执行Tavily搜索时出现问题 - {e}"


@tool
def get_user_preferences(user_id: str) -> str:
    """Get a user's saved preferences."""
    # Simulate a user database
    preferences = {
        "alice": "Loves sci-fi movies, prefers warm weather destinations",
        "bob": "Enjoys comedy films, likes cold climates for travel"
    }
    return preferences.get(user_id.lower(), "No preferences found")


@tool
def book_recommendation(genre: str, user_preferences: str = "") -> str:
    """Get personalized movie recommendations based on genre and user preferences."""
    recommendations = {
        "sci-fi": "Based on your preferences, try: Arrival, Ex Machina, or The Martian",
        "comedy": "Based on your preferences, try: The Big Lebowski, Anchorman, or Bridesmaids"
    }
    return recommendations.get(genre.lower(), "No recommendations available")


# 单次调用
def part1():
    response = model.invoke("LangChain是什么?")
    response.pretty_print()


# 多轮消息
def part2():
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="What is an agent?")
    ]

    response = model.invoke(messages)
    response.pretty_print()


# 返回模型决定调用的工具
def part3():
    tools = [get_weather]
    model_with_tools = model.bind_tools(tools)

    response = model_with_tools.invoke(
        "What's the weather like in Seattle?"
    )

    print(response.tool_calls)


# 用 create_agent 替代 agent loop
def part4():
    agent = create_agent(
        model=model,
        tools=[get_weather],
        system_prompt="You are a helpful assistant."
    )

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": "北京海淀区的天气怎么样？"}
        ]
    })
    # print(result)
    """
    agent.invoke 返回的结果：
    {
      "messages": [
        {
          "type": "HumanMessage",
          "content": "推荐一些科幻电影.",
          "additional_kwargs": {},
          "response_metadata": {},
          "id": "4f22ecfa-cb4c-43d6-8756-661fb345c453"
        },
        {
          "type": "AIMessage",
          "content": "好的！以下是一些经典和值得一看的科幻电影推荐：\n\n## 经典神作\n- **《2001太空漫游》(2001: A Space Odyssey, 1968)** — 库布里克执导，科幻电影的里程碑，探讨人类进化与人工智能\n- **《银翼杀手》(Blade Runner, 1982)** — 赛博朋克美学开山之作，追问\"何为人性\"\n- **《星球大战》系列 (1977-)** — 太空歌剧的巅峰，史诗般的正邪对决\n- **《回到未来》三部曲** — 时光旅行题材的趣味典范\n\n## 烧脑佳作\n- **《盗梦空间》(Inception, 2010)** — 诺兰的多层梦境世界\n- **《黑客帝国》三部曲 (1999-2003)** — 虚拟现实与哲学思辨\n- **《降临》(Arrival, 2016)** — 关于语言、时间与选择的深刻思考\n- **《这个男人来自地球》(The Man from Earth, 2007)** — 零成本却极具张力的对话式科幻\n\n## 现代热门\n- **《星际穿越》(Interstellar, 2014)** — 硬科幻+父女情感，配乐震撼\n- **《火星救援》(The Martian, 2015)** — 乐观幽默的太空生存故事\n- **《沙丘》(Dune, 2021/2024)** — 维伦纽瓦打造的视觉史诗\n- **《湮灭》(Annihilation, 2018)** — 诡异唯美的外星变异之旅\n\n## 动画/其他\n- **《攻壳机动队》(1995)** — 日本赛博朋克经典动画\n- **《E.T.外星人》(1982)** — 斯皮尔伯格的温情科幻\n- **《后天》《2012》** — 灾难片爱好者的选择\n\n如果你告诉我更具体的偏好（比如喜欢太空题材、时间旅行、赛博朋克、还是轻松幽默的），我可以给你更精准的推荐！🎬",
          "additional_kwargs": {
            "refusal": null
          },
          "response_metadata": {
            "token_usage": {
              "completion_tokens": 483,
              "prompt_tokens": 230,
              "total_tokens": 713,
              "completion_tokens_details": {
                "accepted_prediction_tokens": null,
                "audio_tokens": null,
                "reasoning_tokens": 37,
                "rejected_prediction_tokens": null,
                "text_tokens": null
              },
              "prompt_tokens_details": {
                "audio_tokens": null,
                "cache_write_tokens": null,
                "cached_tokens": 0,
                "image_tokens": null,
                "text_tokens": null
              }
            },
            "model_provider": "openai",
            "model_name": "glm-5.3-flash",
            "system_fingerprint": null,
            "id": "20261205141208698cd27704d244e9",
            "finish_reason": "stop",
            "logprobs": null
          },
          "id": "lc_run--01a244d4-d498-71fd-9447-512f24e3d721-0",
          "tool_calls": [],
          "invalid_tool_calls": [],
          "usage_metadata": {
            "input_tokens": 230,
            "output_tokens": 483,
            "total_tokens": 713,
            "input_token_details": {
              "cache_read": 0
            },
            "output_token_details": {
              "reasoning": 37
            }
          }
        }
      ]
    }
    """
    print(result["messages"][-1].content)


# 对话状态保存
def part5():
    # 这里使用的 MemorySaver() 是内存检查点实现，适合教学和开发；如果需要进程重启后仍能恢复，应该使用数据库等持久化存储。
    checkpointer = MemorySaver()

    agent_with_memory = create_agent(
        model=model,
        tools=[get_weather],
        checkpointer=checkpointer
    )

    config = {
        "configurable":
            {
                "thread_id": "conversation-1"
            }
    }

    agent_with_memory.invoke(
        {"messages": [{"role": "user", "content": "My name is Alice."}]},
        config=config
    )

    print("第一轮保存的消息")
    for message in agent_with_memory.get_state(config).values["messages"]:
        message.pretty_print()

    print(100 * "=")
    print()

    # 复用 thread_id，只传入新消息，历史消息由检查点恢复。
    result = agent_with_memory.invoke(
        {"messages": [{"role": "user", "content": "What is my name?"}]},
        config=config,
    )
    print("第二轮回复", result["messages"][-1].content)


# 流式输出
def part6():
    agent = create_agent(
        model=model,
        tools=[get_weather],
        system_prompt="You are a helpful assistant."
    )
    # agent.stream 返回一个 (message, metadata) 元组
    for chunk, _ in agent.stream({"messages": [{"role": "user", "content": "Hello"}]}, stream_mode="messages"):
        if isinstance(chunk, AIMessage) and chunk.content:
            print(chunk.content, end="", flush=True)
            sleep(1)
    print()


# 把前面的知识串起来
def part7():
    assistant = create_agent(
        model=model,
        tools=[
            get_weather,
            get_user_preferences,
            book_recommendation
        ],
        system_prompt="You are a helpful personal assistant.",
        checkpointer=MemorySaver()
    )

    config = {"configurable": {"thread_id": "conversation-1"}}

    assistant.invoke({"messages": [{"role": "user", "content": "我是海波"}]}, config=config)
    result = assistant.invoke({"messages": [{"role": "user", "content": "我叫什么名字"}]}, config=config)
    print(result["messages"][-1].content)


# 把图连起来
def part8():
    """
                    +----------- tool results ------------+
                    v                                     |
    START ----> assistant -------- tool calls --------> tools
                    |
                    +----------- no tool calls -------> END
    :return:
    """
    tools = [get_weather, get_user_preferences, book_recommendation]
    model_with_tools = model.bind_tools(tools)

    def call_model(state: MessagesState):
        messages = [
            SystemMessage(content="You are a helpful personal assistant."),
            *state["messages"],
        ]
        return {"messages": [model_with_tools.invoke(messages)]}

    builder = StateGraph(MessagesState)
    builder.add_node("assistant", call_model)
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")

    return builder.compile(checkpointer=MemorySaver(), name="agent")


def use_part8():
    graph = part8()
    config = {"configurable": {"thread_id": "demo-1"}}

    result = graph.invoke(
        {"messages": [{"role": "user", "content": "请查询 alice 的偏好"}]},
        config=config,
    )
    print(result["messages"][-1].content)

    # 同一个 graph 和 thread_id 会保留上一轮对话
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "根据刚才的偏好推荐电影"}]},
        config=config,
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    # part1()
    # part2()
    # part3()
    # part4()
    # part5()
    # part6()
    # part7()
    part8()
    # use_part8()
