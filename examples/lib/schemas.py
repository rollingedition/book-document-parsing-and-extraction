"""The JSON Schema helpers: pydantic's schema for a model, its keys sorted the way the grammar reads them, and the
keyword and field checks the chapter 3 examples print.

Introduced in chapter 3. The llama-cpp grammar itself is built in recordings/schema.py, where llama-cpp-python is
installed; the examples here never import it.
"""
import json
import re

from pydantic import BaseModel


def json_schema(model: type[BaseModel]) -> dict:
    """pydantic's JSON Schema for the model, as a dict (validation mode, the one the replies are checked against)."""
    return model.model_json_schema()


def dumps(model: type[BaseModel]) -> str:
    """The schema as text with every object's keys sorted. This is the form the grammar is built from, so the
    reply's keys come out in alphabetical order, whatever order the model's fields are declared in."""
    return json.dumps(json_schema(model), sort_keys=True)


def sorted_properties(model: type[BaseModel]) -> list[str]:
    """The property names in the order the grammar writes them: alphabetical, as `dumps` sorts them."""
    return list(json.loads(dumps(model))["properties"])


def allows_null(prop: dict) -> bool:
    """True when a property's schema accepts null: an Optional field is written as anyOf with a null branch."""
    branches = prop.get("anyOf", [prop])
    return any(branch.get("type") == "null" for branch in branches)


def keywords_used(schema, names) -> set[str]:
    """The keywords in `names` that appear anywhere in the schema, at any depth."""
    found = set()
    if isinstance(schema, dict):
        for key, value in schema.items():
            if key in names:
                found.add(key)
            found |= keywords_used(value, names)
    elif isinstance(schema, list):
        for item in schema:
            found |= keywords_used(item, names)
    return found


def enum_fields(schema) -> list[str]:
    """The property names whose schema is an enum (a Literal, written by pydantic as enum)."""
    return [name for name, prop in schema.get("properties", {}).items() if "enum" in prop]


def top_level_keys(text: str) -> list[str]:
    """The keys of a JSON object's top level, in the order the text writes them, read from text that may be cut off.

    A cut-off reply does not parse, so this walks the text and records each string that sits one level down and is
    followed by a colon. The last key it returns is the last key the reply reached before the text ended."""
    keys, depth, i = [], 0, 0
    while i < len(text):
        c = text[i]
        if c == '"':
            j = i + 1
            while j < len(text) and text[j] != '"':
                j += 2 if text[j] == "\\" else 1  # skip the character an escape holds
            k = j + 1
            while k < len(text) and text[k] in " \t\r\n":
                k += 1
            if depth == 1 and text[k:k + 1] == ":":
                keys.append(text[i + 1:j])
            i = j + 1
            continue
        if c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
        i += 1
    return keys


THINK = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL)  # the empty block the 0.6B model writes before its JSON


def strip_think(text: str) -> str:
    """The reply with its leading think block removed; a reply without one comes back unchanged."""
    return THINK.sub("", text)


def parses(text: str) -> bool:
    """True when the text is JSON, whatever its schema."""
    try:
        json.loads(text)
        return True
    except json.JSONDecodeError:
        return False
