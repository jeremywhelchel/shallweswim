"""Tests for the response models' datetime typing."""

import datetime
import inspect
import typing

import pytest
from pydantic import AfterValidator, BaseModel, ValidationError
from pydantic.fields import FieldInfo

from shallweswim import api_types

# UTC instants about the served generation, set from aware values.
UTC_INSTANT_FIELDS = {
    ("LocationStatus", "published_at"),
    ("LocationStatus", "loaded_at"),
}


def _holds_datetime(annotation: object) -> bool:
    if annotation is datetime.datetime:
        return True
    return any(_holds_datetime(arg) for arg in typing.get_args(annotation))


def _is_naive_typed(field: FieldInfo) -> bool:
    """Whether the field's datetime carries the naive validator.

    Pydantic keeps the validator in `field.metadata` for a bare field and
    inside the union's `Annotated` member for an optional one.
    """
    if any(isinstance(m, AfterValidator) for m in field.metadata):
        return True
    return any(
        typing.get_origin(arg) is typing.Annotated
        and any(isinstance(m, AfterValidator) for m in arg.__metadata__)
        for arg in typing.get_args(field.annotation)
    )


def test_aware_datetime_is_rejected_for_a_wall_time_field() -> None:
    aware = datetime.datetime(2026, 5, 13, 6, 0, tzinfo=datetime.UTC)
    with pytest.raises(ValidationError, match="naive"):
        api_types.TideEntry.model_validate(
            {"time": aware, "type": "high", "prediction": 4.0}
        )


def test_every_response_datetime_field_is_naive_typed() -> None:
    checked = 0
    for name, model in inspect.getmembers(api_types, inspect.isclass):
        if not issubclass(model, BaseModel) or model.__module__ != api_types.__name__:
            continue
        for field_name, field in model.model_fields.items():
            if not _holds_datetime(field.annotation):
                continue
            if (name, field_name) in UTC_INSTANT_FIELDS:
                continue
            checked += 1
            assert _is_naive_typed(field), (
                f"{name}.{field_name} must use api_types.NaiveDatetime"
            )
    assert checked
