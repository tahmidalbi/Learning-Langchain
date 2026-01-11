from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import Tool, tool
from langchain_openai import ChatOpenAI
from typing import Any, List
from callbacks import AgentCallbackHandler

load_dotenv()


def find_tool_by_name(tools: List[Tool], tool_name: str) -> Tool:

    for tool in tools:
        if tool.name == tool_name:
            return tool
    raise ValueError(f"Tool wtih name {tool_name} not found")

@tool
def get_text_length(text:str)->int:
    """Returns the length of a text by characters"""
    print(f"get_text_length enter with {text=}")
    text=text.strip("'\n").strip(
        '"'
    )#stripping away non alphabetic characters just in case
    return len(text)

def main():
    print("check")
    tools=[get_text_length]

    llm = ChatOpenAI(
        temperature=0,
        callbacks=[AgentCallbackHandler()],
    ).bind_tools(tools)

    messages: list[Any] = [
        HumanMessage(content="What is the length of the word: DOG")
    ]

    while True:
        ai_message = llm.invoke(messages)
        messages.append(ai_message)

        tool_calls = getattr(ai_message, "tool_calls", None) or []
        if not tool_calls:
            print(ai_message.content)
            break

        for tool_call in tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call.get("args") or {}
            tool_call_id = tool_call["id"]

            tool_to_use = find_tool_by_name(tools, tool_name)
            observation = tool_to_use.invoke(tool_args)
            print(f"{tool_name=} {tool_args=} {observation=}")

            messages.append(
                ToolMessage(content=str(observation), tool_call_id=tool_call_id)
            )

if __name__ == "__main__":
    main()