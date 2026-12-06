"""Explicit model registry and config-friendly constructors."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, TypeVar

from src.models.base import ModelBase
from src.models.cnn_small import SmallCNN, SmallCNNBN
from src.models.mlp import MLP
from src.models.resnet_cifar import ResNetCIFAR

ModelFactory = Callable[..., ModelBase]
FactoryT = TypeVar("FactoryT", bound=ModelFactory)

MODEL_REGISTRY: dict[str, ModelFactory] = {}


def register_model(name: str) -> Callable[[FactoryT], FactoryT]:
    """Register a model constructor under a normalized, unique name."""

    normalized = _normalize_name(name)

    def decorator(factory: FactoryT) -> FactoryT:
        if normalized in MODEL_REGISTRY and MODEL_REGISTRY[normalized] is not factory:
            raise KeyError(f"model {normalized!r} is already registered")
        MODEL_REGISTRY[normalized] = factory
        return factory

    return decorator


def _normalize_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("model name must be a non-empty string")
    return name.strip().lower().replace("-", "_")


def _shape_tuple(value: object) -> tuple[int, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError("input_shape must be a sequence of positive integers")
    shape = tuple(int(dimension) for dimension in value)
    if not shape or any(dimension <= 0 for dimension in shape):
        raise ValueError("input_shape must contain positive dimensions")
    return shape


def _normalize_constructor_kwargs(name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
    result = dict(kwargs)
    input_shape_value = result.pop("input_shape", None)
    if input_shape_value is not None:
        input_shape = _shape_tuple(input_shape_value)
        if name in {"mlp", "mlp_512", "mlp512"}:
            inferred = math.prod(input_shape)
            if "input_dim" in result and int(result["input_dim"]) != inferred:
                raise ValueError("input_dim conflicts with input_shape")
            result["input_dim"] = inferred
        else:
            # Dataset shapes are canonical CHW.  A two-dimensional shape is
            # accepted as a single-channel image for convenience in tests.
            inferred_channels = input_shape[0] if len(input_shape) >= 3 else 1
            if "in_channels" in result and int(result["in_channels"]) != inferred_channels:
                raise ValueError("in_channels conflicts with input_shape")
            result["in_channels"] = inferred_channels

    if "n_classes" in result:
        if "num_classes" in result and result["num_classes"] != result["n_classes"]:
            raise ValueError("n_classes conflicts with num_classes")
        result["num_classes"] = result.pop("n_classes")
    if "in_features" in result:
        if "input_dim" in result and result["input_dim"] != result["in_features"]:
            raise ValueError("in_features conflicts with input_dim")
        result["input_dim"] = result.pop("in_features")
    return result


def available_models() -> tuple[str, ...]:
    """Return registered canonical names in stable order."""

    return tuple(sorted(MODEL_REGISTRY))


def get_model_factory(name: str) -> ModelFactory:
    normalized = _normalize_name(name)
    try:
        return MODEL_REGISTRY[normalized]
    except KeyError as error:
        choices = ", ".join(available_models())
        raise KeyError(f"unknown model {name!r}; available models: {choices}") from error


def create_model(name: str, /, **kwargs: Any) -> ModelBase:
    """Instantiate a registered model."""

    normalized = _normalize_name(name)
    factory = get_model_factory(normalized)
    return factory(**_normalize_constructor_kwargs(normalized, kwargs))


def build_model(spec: str | Mapping[str, Any] | object, /, **overrides: Any) -> ModelBase:
    """Build from a name, mapping, dataclass-like object, or Pydantic config."""

    if isinstance(spec, str):
        return create_model(spec, **overrides)
    if isinstance(spec, Mapping):
        values = dict(spec)
    elif hasattr(spec, "model_dump"):
        values = dict(spec.model_dump())
    elif hasattr(spec, "__dict__"):
        values = dict(vars(spec))
    else:
        raise TypeError("model spec must be a name, mapping, or config object")

    raw_name = values.pop("name", values.pop("architecture", values.pop("model", None)))
    if raw_name is None:
        raise ValueError("model spec must define 'name' or 'architecture'")
    values.update(overrides)
    return create_model(str(raw_name), **values)


def _register_defaults() -> None:
    aliases: dict[str, ModelFactory] = {
        "mlp": MLP,
        "mlp_512": MLP,
        "mlp512": MLP,
        "cnn_small": SmallCNN,
        "small_cnn": SmallCNN,
        "cnn_small_bn": SmallCNNBN,
        "small_cnn_bn": SmallCNNBN,
        "resnet18_cifar": ResNetCIFAR,
        "resnet_cifar": ResNetCIFAR,
    }
    for name, factory in aliases.items():
        MODEL_REGISTRY[name] = factory


_register_defaults()

get_model = create_model


__all__ = [
    "MODEL_REGISTRY",
    "ModelFactory",
    "available_models",
    "build_model",
    "create_model",
    "get_model",
    "get_model_factory",
    "register_model",
]
