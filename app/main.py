import argparse
import os
import sys
import json

from openai import OpenAI

API_KEY = os.getenv("OPENROUTER_API_KEY")
BASE_URL = os.getenv("OPENROUTER_BASE_URL", default="https://openrouter.ai/api/v1")

tool_ls = [
    {
            "type": "function",
            "function":{
                "name": "Read",
                "description": "Read and return the contents of a file",
                "parameters": {
                "type": "object",
                "properties": {
                    "file_path": {
                    "type": "string",
                    "description": "The path to the file to read"
                    }
                },
                "required": ["file_path"]
            }
        }
    },
    {
            "type": "function",
            "function": {
                "name": "Write",
                "description": "Write content to a file",
                "parameters": {
                "type": "object",
                "required": ["file_path", "content"],
                "properties": {
                    "file_path": {
                    "type": "string",
                    "description": "The path of the file to write to"
                    },
                    "content": {
                    "type": "string",
                    "description": "The content to write to the file"
                    }
                }
            }
        }
    },
    {
            "type": "function",
            "function": {
                "name": "Bash",
                "description": "Execute a shell command",
                "parameters": {
                "type": "object",
                "required": ["command"],
                "properties": {
                    "command": {
                    "type": "string",
                    "description": "The command to execute"
                    }
                }
            }
        }
    }
]
def main():
    p = argparse.ArgumentParser()
    p.add_argument("-p", required=True)
    args = p.parse_args()

    if not API_KEY:
        raise RuntimeError("OPENROUTER_API_KEY is not set")

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    messages = [{"role": "user", "content": args.p}]

    while True:
        chat = client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=messages,
            tools=tool_ls,
        )

        if not chat.choices or len(chat.choices) == 0:
            raise RuntimeError("no choices in response")
        
        # This is the output message from the assistant
        assistant_message = chat.choices[0].message
        # Append latest assistant message
        messages.append(assistant_message)

        tool_calls = getattr(assistant_message, "tool_calls", None)
        # If LLM calls a tool, run it and append result as a tool message, else stop
        if tool_calls:
            for tool_call in tool_calls:
                if tool_call.function.name == "Read":
                    args_dict = json.loads(tool_call.function.arguments)
                    file_path = args_dict.get("file_path")
                    with open(file_path, "r") as f:
                        file_contents = f.read()
                    # Append tool result message to the messages array
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": file_contents,
                    }
                    messages.append(tool_message)
                elif tool_call.function.name == "Write":
                    args_dict = json.loads(tool_call.function.arguments)
                    file_path = args_dict.get("file_path")
                    content = args_dict.get("content")
                    with open(file_path, "w") as f:
                        f.write(content)
                    # Append tool result message to the messages array
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": f"Wrote content to {file_path}",
                    }
                    messages.append(tool_message)
                elif tool_call.function.name == "Bash":
                    import subprocess
                    args_dict = json.loads(tool_call.function.arguments)
                    command = args_dict.get("command")
                    result = subprocess.run(command, shell=True, capture_output=True, text=True)
                    output = result.stdout + result.stderr
                    # Append tool result message to the messages array
                    tool_message = {
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": output,
                    }
                    messages.append(tool_message)
            # Continue the loop for next model turn
        else:
            # No tool calls: print and exit
            print(assistant_message.content)
            return

if __name__ == "__main__":
    main()