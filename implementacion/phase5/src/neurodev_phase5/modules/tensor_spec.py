"""Contratos explícitos de layout, forma, dtype y ejes semánticos."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any


class TensorLayout(StrEnum):
    BD = "BD"
    BTD = "BTD"
    BCHW = "BCHW"


_LAYOUT_AXES = {
    TensorLayout.BD: ("batch", "feature"),
    TensorLayout.BTD: ("batch", "time", "feature"),
    TensorLayout.BCHW: ("batch", "channel", "height", "width"),
}


@dataclass(frozen=True, slots=True)
class TensorSpec:
    layout: TensorLayout
    shape: tuple[int | None, ...]
    dtype: str = "float32"
    semantic_axes: tuple[str, ...] = ()
    variable_axes: tuple[int, ...] = (0,)

    def __post_init__(self) -> None:
        expected_axes = _LAYOUT_AXES[self.layout]
        if len(self.shape) != len(expected_axes):
            raise ValueError("shape rank does not match tensor layout")
        axes = self.semantic_axes or expected_axes
        object.__setattr__(self, "semantic_axes", axes)
        if len(axes) != len(self.shape) or len(set(axes)) != len(axes):
            raise ValueError("semantic axes must be unique and match rank")
        if any(axis < 0 or axis >= len(self.shape) for axis in self.variable_axes):
            raise ValueError("variable axis is out of range")
        if any(value is not None and value <= 0 for value in self.shape):
            raise ValueError("fixed dimensions must be positive")

    def compatible_with(self, target: TensorSpec) -> bool:
        if self.layout is not target.layout or self.dtype != target.dtype:
            return False
        if self.semantic_axes != target.semantic_axes:
            return False
        return all(
            left == right or left is None or right is None
            for left, right in zip(self.shape, target.shape, strict=True)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "layout": self.layout.value,
            "shape": self.shape,
            "dtype": self.dtype,
            "semantic_axes": self.semantic_axes,
            "variable_axes": self.variable_axes,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> TensorSpec:
        return cls(
            TensorLayout(payload["layout"]),
            tuple(value if value is None else int(value) for value in payload["shape"]),
            str(payload["dtype"]),
            tuple(str(value) for value in payload["semantic_axes"]),
            tuple(int(value) for value in payload["variable_axes"]),
        )
