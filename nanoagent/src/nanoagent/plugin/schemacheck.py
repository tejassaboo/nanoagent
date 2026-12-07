"""What is wrong with a JSON value, said against its JSON Schema in words a model can act on.

A ``runner: agent`` task ends at ``submit``, whose input is the task's output schema
(:func:`slimconfig.output_schema` of its output class). :func:`violations` checks a submitted value
against that schema and returns EVERY problem at once, each one line led by its field's path
(``clause``, ``legs[0].cabin``): a value outside a closed list with the values the list allows, a
missing or unknown field, a value of the wrong type. :func:`violations_message` joins them into the
text the model reads. Nothing here knows a plugin: the lines come from the schema alone, so they
hold for any task of any plugin.

The lines are deterministic: sorted by path, in the order the schema lists a field's values.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError

ENUM_SHOWN = 80  # the most allowed values one line lists, the rest counted as "and K more"
VALUE_SHOWN = 80  # the most characters of a rejected value one line quotes
TOP = "(top level)"  # the path of the value itself

_TYPE_NAMES = {dict: "object", list: "array", str: "string", bool: "boolean", int: "integer", float: "number", type(None): "null"}
_NULL = {"type": "null"}


def violations(value: Any, schema: dict[str, Any], *, enum_shown: int = ENUM_SHOWN) -> list[str]:
    """Every way ``value`` breaks ``schema``, one line each, sorted by path; empty when it matches."""
    found: dict[tuple[tuple[tuple[int, str], ...], str], None] = {}
    for error in Draft202012Validator(schema).iter_errors(value):
        for path, text in _lines(error, enum_shown, nullable=False):
            # Sorted with a list index as a number, so legs[2] comes before legs[10].
            key = tuple((0, f"{part:012d}") if isinstance(part, int) else (1, part) for part in path)
            found[(key, f"{_path(path)}: {text}")] = None
    return [line for _, line in sorted(found)]


def violations_message(what: str, lines: list[str]) -> str:
    """The text for a model whose ``what`` (such as "the submit arguments") has the problems ``lines``."""
    count = f"{len(lines)} problem{'' if len(lines) == 1 else 's'}"
    return f"{what} do not match the schema ({count}). Fix all of them in one call:\n" + "\n".join(f"- {line}" for line in lines)


def _path(parts: Iterable[str | int]) -> str:
    text = ""
    for part in parts:
        text += f"[{part}]" if isinstance(part, int) else (f".{part}" if text else part)
    return text or TOP


def _shown(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return text if len(text) <= VALUE_SHOWN else f"{text[: VALUE_SHOWN - 1]}…"


def _listed(values: list[Any], shown: int) -> str:
    listed = ", ".join(json.dumps(item, ensure_ascii=False, default=str) for item in values[:shown])
    return listed if len(values) <= shown else f"{listed}, … and {len(values) - shown} more"


def _type_name(value: Any) -> str:
    return _TYPE_NAMES.get(type(value), type(value).__name__)


def _lines(error: ValidationError, enum_shown: int, *, nullable: bool) -> Iterator[tuple[tuple[str | int, ...], str]]:
    """The lines of one schema error as ``(path, text)``; ``nullable`` when null would also do there."""
    path = tuple(error.absolute_path)
    instance, wanted = error.instance, error.validator_value
    or_null = ", or null" if nullable else ""
    match error.validator:
        case "enum":
            subject = "key" if "propertyNames" in error.absolute_schema_path else "value"
            yield path, f"{subject} {_shown(instance)} is not allowed. Allowed {subject}s: {_listed(list(wanted), enum_shown)}{or_null}"
        case "required":
            for name in wanted:
                if name not in instance:
                    yield (*path, name), "missing required field"
        case "type":
            names = wanted if isinstance(wanted, list) else [wanted]
            yield path, f"expected {' or '.join(names)}{or_null}, got {_type_name(instance)}: {_shown(instance)}"
        case "additionalProperties" if wanted is False:
            declared = list(error.schema.get("properties", {}))
            for name in instance:
                if name not in declared:
                    yield (*path, name), f"unknown field. Fields here: {_listed(declared, enum_shown)}"
        case "anyOf" | "oneOf":
            yield from _branch_lines(error, enum_shown, nullable)
        case _:
            yield path, error.message if len(error.message) <= 2 * VALUE_SHOWN else f"{error.message[: 2 * VALUE_SHOWN - 1]}…"


def _branch_lines(error: ValidationError, enum_shown: int, nullable: bool) -> Iterator[tuple[tuple[str | int, ...], str]]:
    """The lines of a value that matches none of an ``anyOf``/``oneOf``: those of the one form it was meant as.

    ``T | None`` is ``anyOf: [T, null]``, so a value that is not null is held to ``T``. A union of
    classes is a ``oneOf`` of objects of one key each, so a value with one of those keys is held to
    that key's form. A value meant as none of them gets one line naming the forms.
    """
    branches: list[Any] = list(error.validator_value)
    nullable = nullable or _NULL in branches
    by_branch: dict[int, list[ValidationError]] = {}
    for inner in error.context or ():
        by_branch.setdefault(int(inner.relative_schema_path[0]), []).append(inner)
    forms = [index for index, branch in enumerate(branches) if branch != _NULL and index in by_branch]
    if len(forms) > 1:
        # The forms the value has the shape of: those whose errors are all inside the value.
        forms = [index for index in forms if all(inner.relative_path for inner in by_branch[index])]
    if len(forms) == 1:
        for inner in by_branch[forms[0]]:
            yield from _lines(inner, enum_shown, nullable=nullable and not inner.relative_path)
        return
    path = tuple(error.absolute_path)
    keys = [branch["required"][0] for branch in branches if isinstance(branch, dict) and len(branch.get("required", [])) == 1]
    if len(keys) == len([branch for branch in branches if branch != _NULL]):
        text = f"expected an object with exactly one of the keys {_listed(keys, enum_shown)}"
        yield path, f"{text}{', or null' if nullable else ''}, got {_type_name(error.instance)}: {_shown(error.instance)}"
    else:
        yield path, f"matches {'more than one' if error.validator == 'oneOf' and not error.context else 'none'} of the allowed forms: {_shown(error.instance)}"
