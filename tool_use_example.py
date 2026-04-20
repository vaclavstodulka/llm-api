"""
Spuštění:
    pip install -r requirements.txt
    # do .env přidej: OPENROUTER_API_KEY=sk-or-v1-...
    python tool_use_example.py
"""

import json
import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

MODEL_ID = "nvidia/nemotron-3-super-120b-a12b:free"

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.environ["OPENROUTER_API_KEY"],
)


def calculate(expression: str) -> str:
    """Vyhodnotí matematický výraz."""
    allowed = set("0123456789+-*/(). ")
    if not set(expression) <= allowed:
        return "Chyba: výraz obsahuje nepovolené znaky."
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        return f"Chyba při výpočtu: {e}"


TOOLS_IMPL = {"calculate": calculate}

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Vyhodnotí matematický výraz a vrátí výsledek.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": 'Matematický výraz, např. "(25 * 4) + 17"',
                    }
                },
                "required": ["expression"],
            },
        },
    }
]


def main() -> None:
    messages = [
        {
            "role": "user",
            "content": "Kolik je (25 * 4) + 17, a pak to vyděl třemi?",
        }
    ]

    # 1) První volání — model se rozhodne, zda použije nástroj
    response = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
        tools=TOOLS_SCHEMA,
    )
    msg = response.choices[0].message
    messages.append(msg.model_dump(exclude_none=True))

    if not msg.tool_calls:
        print(msg.content)
        return

    # 2) Vykonáme všechna volání nástrojů a vrátíme výsledky zpět
    for call in msg.tool_calls:
        name = call.function.name
        args = json.loads(call.function.arguments)
        print(f"[volání] {name}({args})")
        result = TOOLS_IMPL[name](**args)
        print(f"[výsledek] {result}")
        messages.append(
            {
                "role": "tool",
                "tool_call_id": call.id,
                "content": result,
            }
        )

    # 3) Druhé volání — model zformuluje finální odpověď
    final = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
        tools=TOOLS_SCHEMA,
    )
    print(f"\n[odpověď]\n{final.choices[0].message.content}")


if __name__ == "__main__":
    main()
