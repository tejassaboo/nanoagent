"""A rejected ``submit`` names every problem at once, with the values its schema allows (nanoagent.plugin.schemacheck)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum
from typing import Annotated, Any

from slimconfig import Output, output_schema

from nanoagent.core.agent import Agent, Reply, StopReason, ToolCall
from nanoagent.plugin.manifest import TaskDefinition
from nanoagent.plugin.schemacheck import ENUM_SHOWN, violations, violations_message
from nanoagent.plugin.tasks import SubmitTool


class Decision(Enum):
    BOOK = "BOOK"
    REFUSE = "REFUSE"


class Cabin(Enum):
    ECONOMY = "ECONOMY"
    BUSINESS = "BUSINESS"
    NONE = "NONE"


Code = Enum("Code", {f"CODE_{index:03d}": f"CODE_{index:03d}" for index in range(ENUM_SHOWN + 5)})


@dataclass
class Leg(Output):
    origin: str
    cabin: Cabin


@dataclass
class Card(Output):
    last4: str


@dataclass
class Invoice(Output):
    number: int


@dataclass
class Booking(Output):
    decision: Annotated[Decision, "What to do"]
    offer_id: str
    price: float
    legs: list[Leg]
    code: Code
    upgrade: Cabin | None
    payment: Card | Invoice
    refund: Card | Invoice | None
    seats: dict[Cabin, int]


SCHEMA = output_schema(Booking)


def booking(**changes: Any) -> dict[str, Any]:
    good = {
        "decision": "BOOK",
        "offer_id": "X1",
        "price": 120,
        "legs": [{"origin": "ANC", "cabin": "ECONOMY"}, {"origin": "SEA", "cabin": "BUSINESS"}],
        "code": "CODE_001",
        "upgrade": None,
        "payment": {"Card": {"last4": "4242"}},
        "refund": None,
        "seats": {"ECONOMY": 2},
    }
    return {**good, **changes}


def task() -> TaskDefinition:
    return TaskDefinition(
        id="book",
        description="Book a flight",
        runner="agent",
        tools=(),
        input_class="Booking",
        input=SCHEMA,
        output_class="Booking",
        output=SCHEMA,
        reference=None,
        instructions="",
        input_type=Booking,
        output_type=Booking,
    )


def test_a_valid_value_has_no_violations() -> None:
    assert violations(booking(), SCHEMA) == []
    assert violations(booking(upgrade="BUSINESS", payment={"Invoice": {"number": 7}}, price=99.5), SCHEMA) == []


def test_a_value_outside_a_closed_list_gets_the_list() -> None:
    assert violations(booking(decision="60.040"), SCHEMA) == ['decision: value "60.040" is not allowed. Allowed values: "BOOK", "REFUSE"']


def test_every_bad_field_is_reported_at_once_sorted_by_path() -> None:
    value = booking(decision="MAYBE", offer_id=7, upgrade="FIRST")
    del value["price"]
    value["note"] = "extra"
    assert violations(value, SCHEMA) == [
        'decision: value "MAYBE" is not allowed. Allowed values: "BOOK", "REFUSE"',
        "note: unknown field. Fields here: " + ", ".join(f'"{name}"' for name in SCHEMA["properties"]),
        "offer_id: expected string, got integer: 7",
        "price: missing required field",
        'upgrade: value "FIRST" is not allowed. Allowed values: "ECONOMY", "BUSINESS", "NONE", or null',
    ]
    assert violations(value, SCHEMA) == violations(dict(reversed(value.items())), SCHEMA)


def test_wrong_types_name_what_was_expected_and_given() -> None:
    assert violations(booking(price="cheap", legs="ANC-SEA", offer_id=None), SCHEMA) == [
        'legs: expected array, got string: "ANC-SEA"',
        "offer_id: expected string, got null: null",
        'price: expected number, got string: "cheap"',
    ]
    assert violations(booking(upgrade=3), SCHEMA) == ['upgrade: value 3 is not allowed. Allowed values: "ECONOMY", "BUSINESS", "NONE", or null']


def test_a_nested_field_is_named_by_its_path() -> None:
    legs = [{"origin": "ANC", "cabin": "ECONOMY"}] * 10 + [{"origin": "SEA", "cabin": "Coach"}]
    legs[2] = {"cabin": "ECONOMY", "stops": 1}
    assert violations(booking(legs=legs), SCHEMA) == [
        "legs[2].origin: missing required field",
        'legs[2].stops: unknown field. Fields here: "origin", "cabin"',
        'legs[10].cabin: value "Coach" is not allowed. Allowed values: "ECONOMY", "BUSINESS", "NONE"',
    ]


def test_a_union_of_classes_is_held_to_the_form_it_names() -> None:
    assert violations(booking(payment={"Card": {"last4": 4242}}), SCHEMA) == ["payment.Card.last4: expected string, got integer: 4242"]
    assert violations(booking(payment={"last4": "4242"}), SCHEMA) == [
        'payment: expected an object with exactly one of the keys "Card", "Invoice", got object: {"last4": "4242"}'
    ]


def test_a_union_that_may_be_null_says_so() -> None:
    assert violations(booking(refund="Card"), SCHEMA) == ['refund: expected an object with exactly one of the keys "Card", "Invoice", or null, got string: "Card"']
    assert violations(booking(refund={"Invoice": {"number": "7"}}), SCHEMA) == ['refund.Invoice.number: expected integer, got string: "7"']


def test_a_mapping_key_outside_its_closed_list_gets_the_list() -> None:
    assert violations(booking(seats={"COACH": 1, "ECONOMY": "two"}), SCHEMA) == [
        'seats: key "COACH" is not allowed. Allowed keys: "ECONOMY", "BUSINESS", "NONE"',
        'seats.ECONOMY: expected integer, got string: "two"',
    ]


def test_a_long_list_is_cut_and_the_rest_counted() -> None:
    [line] = violations(booking(code="OTHER"), SCHEMA)
    assert f'"CODE_{ENUM_SHOWN - 1:03d}", … and 5 more' in line
    assert f"CODE_{ENUM_SHOWN:03d}" not in line
    [short] = violations(booking(code="OTHER"), SCHEMA, enum_shown=2)
    assert short == f'code: value "OTHER" is not allowed. Allowed values: "CODE_000", "CODE_001", … and {ENUM_SHOWN + 3} more'


def test_a_long_rejected_value_is_cut() -> None:
    [line] = violations(booking(decision="x" * 500), SCHEMA)
    assert len(line) < 200 and "…" in line


def test_the_message_counts_and_lists_the_problems() -> None:
    assert violations_message("the submit arguments", ["a: missing required field"]) == (
        "the submit arguments do not match the schema (1 problem). Fix all of them in one call:\n- a: missing required field"
    )
    assert "(2 problems)" in violations_message("the submit arguments", ["a: x", "b: y"])


async def test_submit_tells_the_model_every_problem_and_the_allowed_values() -> None:
    submit = SubmitTool(task())
    text, is_error = await submit.invoke(**booking(decision="60.040", upgrade="LOWEST_FARE_AVAILABLE"))
    assert is_error and submit.output is None
    assert text == (
        "Error: ValueError: the submit arguments do not match the schema (2 problems). Fix all of them in one call:\n"
        '- decision: value "60.040" is not allowed. Allowed values: "BOOK", "REFUSE"\n'
        '- upgrade: value "LOWEST_FARE_AVAILABLE" is not allowed. Allowed values: "ECONOMY", "BUSINESS", "NONE", or null'
    )
    assert await submit.invoke(**booking()) == ("Submitted.", False)
    assert submit.output == booking()
    # A later rejected submission leaves the accepted one in place, as before.
    assert (await submit.invoke(**booking(decision="NO")))[1] is True
    assert submit.output == booking()


async def test_what_the_schema_cannot_say_is_still_the_output_classes_error() -> None:
    # JSON Schema counts 2.0 as an integer; the output class does not.
    submit = SubmitTool(task())
    text, is_error = await submit.invoke(**booking(seats={"ECONOMY": 2.0}))
    assert (text, is_error) == ("Error: ValueError: Booking.seats[ECONOMY] is not a int: 2.0", True)
    assert submit.output is None


class Scripted:
    def __init__(self, *replies: Reply) -> None:
        self._replies = list(replies)
        self.requests: list[list[dict]] = []

    async def query(self, messages, tools, on_delta=None, **_):
        self.requests.append([dict(message) for message in messages])
        return self._replies[len(self.requests) - 1]


def submits(call_id: str, value: dict[str, Any]) -> Reply:
    return Reply(content=None, tool_calls=[ToolCall(id=call_id, name="submit", arguments=json.dumps(value))])


async def test_a_rejected_submit_does_not_end_a_run_that_stops_on_submit() -> None:
    submit = SubmitTool(task())
    model = Scripted(submits("a", booking(decision="60.040")), submits("b", booking()), Reply(content="never asked"))
    result = await Agent(model, [submit], system_prompt="s").run("go", stop_after_tool="submit")
    assert (result.stop_reason, result.steps) == (StopReason.SUBMITTED, 2)
    assert [row["is_error"] for row in result.tool_calls] == [True, False]
    fed_back = model.requests[1][-1]
    assert fed_back["role"] == "tool" and 'Allowed values: "BOOK", "REFUSE"' in fed_back["content"]
    assert submit.output == booking()


async def test_a_run_with_only_rejected_submits_has_no_submission() -> None:
    submit = SubmitTool(task())
    model = Scripted(submits("a", booking(decision="60.040")), Reply(content="I give up."))
    result = await Agent(model, [submit], system_prompt="s").run("go", stop_after_tool="submit")
    assert result.stop_reason is StopReason.ANSWER
    assert submit.output is None  # what run_task raises TaskNotSubmitted on
