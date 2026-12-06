"""Exact function-preserving reparameterizations (family D controls).

The public transformations return a deep-copied model by default.  Passing
``inplace=True`` is explicit and useful for profiling a pre-existing replica.
All exactness claims concern positive scaling and ``eval()`` mode for BatchNorm.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, TypeAlias, cast

import torch
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm

LayerRef: TypeAlias = str | nn.Module


@dataclass(frozen=True, slots=True)
class SymmetryTarget:
    producer: str
    consumer: str | None = None
    batch_norm: str | None = None


def _name_of(model: nn.Module, reference: LayerRef | None) -> str | None:
    if reference is None:
        return None
    if isinstance(reference, str):
        if reference not in dict(model.named_modules()):
            raise KeyError(f"model has no module named {reference!r}")
        return reference
    for name, module in model.named_modules():
        if module is reference:
            return cast(str, name)
    raise ValueError("module reference does not belong to model")


def _get_module(model: nn.Module, name: str | None) -> nn.Module | None:
    return None if name is None else model.get_submodule(name)


def _output_width(module: nn.Module) -> int:
    if isinstance(module, nn.Linear):
        return module.out_features
    if isinstance(module, nn.Conv2d):
        return module.out_channels
    raise TypeError("producer must be Linear or Conv2d")


def _compatible(producer: nn.Module, consumer: nn.Module) -> bool:
    width = _output_width(producer)
    if isinstance(consumer, nn.Conv2d):
        return consumer.groups == 1 and consumer.in_channels == width
    if isinstance(consumer, nn.Linear):
        if isinstance(producer, nn.Linear):
            return consumer.in_features == width
        return consumer.in_features % width == 0
    return False


def _find_residual_inner_pair(model: nn.Module) -> SymmetryTarget | None:
    """Find conv1->BN->conv2 inside a torchvision-style residual block."""

    names = {id(module): name for name, module in model.named_modules()}
    for _, block in model.named_modules():
        conv1 = getattr(block, "conv1", None)
        conv2 = getattr(block, "conv2", None)
        bn1 = getattr(block, "bn1", None)
        if (
            isinstance(conv1, nn.Conv2d)
            and isinstance(conv2, nn.Conv2d)
            and isinstance(bn1, _BatchNorm)
            and _compatible(conv1, conv2)
            and id(conv1) in names
            and id(conv2) in names
            and id(bn1) in names
        ):
            return SymmetryTarget(names[id(conv1)], names[id(conv2)], names[id(bn1)])
    return None


def _find_feedforward_pair(model: nn.Module) -> SymmetryTarget:
    modules = dict(model.named_modules())
    named = list(model.named_modules())
    for index, (producer_name, producer) in enumerate(named):
        if not isinstance(producer, (nn.Linear, nn.Conv2d)):
            continue
        matching_bn = _matching_sibling_bn(producer_name, producer, modules)
        width = _output_width(producer)
        for candidate_name, candidate in named[index + 1 :]:
            if isinstance(candidate, _BatchNorm) and candidate.num_features == width:
                matching_bn = candidate_name
                continue
            if isinstance(candidate, (nn.Linear, nn.Conv2d)) and _compatible(producer, candidate):
                return SymmetryTarget(producer_name, candidate_name, matching_bn)
    raise ValueError("could not find a compatible hidden Linear/Conv pair")


def _matching_sibling_bn(
    producer_name: str,
    producer: nn.Module,
    modules: dict[str, nn.Module],
) -> str | None:
    """Resolve conventional ``convN`` -> ``bnN`` registration out of order."""

    prefix, separator, basename = producer_name.rpartition(".")
    if basename.startswith("conv"):
        bn_basename = f"bn{basename.removeprefix('conv')}"
        candidate_name = f"{prefix}.{bn_basename}" if separator else bn_basename
        candidate = modules.get(candidate_name)
        if isinstance(candidate, _BatchNorm) and candidate.num_features == _output_width(producer):
            return candidate_name
    return None


def _resolve_pair(
    model: nn.Module,
    producer: LayerRef | None,
    consumer: LayerRef | None,
    batch_norm: LayerRef | None,
    *,
    prefer_residual_inner: bool,
) -> SymmetryTarget:
    producer_name = _name_of(model, producer)
    consumer_name = _name_of(model, consumer)
    batch_norm_name = _name_of(model, batch_norm)
    if producer_name is None and consumer_name is None:
        if prefer_residual_inner:
            residual = _find_residual_inner_pair(model)
            if residual is not None:
                return residual
        return _find_feedforward_pair(model)
    if producer_name is None or consumer_name is None:
        raise ValueError("producer and consumer must be supplied together")
    producer_module = model.get_submodule(producer_name)
    consumer_module = model.get_submodule(consumer_name)
    if not isinstance(producer_module, (nn.Linear, nn.Conv2d)) or not isinstance(
        consumer_module, (nn.Linear, nn.Conv2d)
    ):
        raise TypeError("producer/consumer must be Linear or Conv2d")
    if not _compatible(producer_module, consumer_module):
        raise ValueError("producer and consumer widths are incompatible")
    if batch_norm_name is not None:
        bn_module = model.get_submodule(batch_norm_name)
        if not isinstance(bn_module, _BatchNorm):
            raise TypeError("batch_norm must reference a BatchNorm module")
        if bn_module.num_features != _output_width(producer_module):
            raise ValueError("BatchNorm width does not match producer output")
    return SymmetryTarget(producer_name, consumer_name, batch_norm_name)


def _validated_permutation(
    permutation: Tensor | None, width: int, *, seed: int, device: torch.device
) -> Tensor:
    if permutation is None:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) % (2**63 - 1))
        permutation = torch.randperm(width, generator=generator)
    permutation = torch.as_tensor(permutation, dtype=torch.long).reshape(-1)
    if permutation.numel() != width:
        raise ValueError(f"permutation has length {permutation.numel()}, expected {width}")
    if not torch.equal(torch.sort(permutation.cpu()).values, torch.arange(width)):
        raise ValueError("permutation must contain every unit index exactly once")
    return permutation.to(device=device)


def _permute_producer_(producer: nn.Linear | nn.Conv2d, permutation: Tensor) -> None:
    with torch.no_grad():
        producer.weight.copy_(producer.weight.index_select(0, permutation))
        if producer.bias is not None:
            producer.bias.copy_(producer.bias.index_select(0, permutation))


def _permute_bn_(batch_norm: _BatchNorm, permutation: Tensor) -> None:
    with torch.no_grad():
        if batch_norm.affine:
            assert batch_norm.weight is not None and batch_norm.bias is not None
            batch_norm.weight.copy_(batch_norm.weight.index_select(0, permutation))
            batch_norm.bias.copy_(batch_norm.bias.index_select(0, permutation))
        if batch_norm.track_running_stats:
            if batch_norm.running_mean is not None:
                batch_norm.running_mean.copy_(batch_norm.running_mean.index_select(0, permutation))
            if batch_norm.running_var is not None:
                batch_norm.running_var.copy_(batch_norm.running_var.index_select(0, permutation))


def _transform_consumer_inputs_(
    consumer: nn.Module,
    producer: nn.Module,
    index_or_scale: Tensor,
    *,
    permutation: bool,
) -> None:
    """Permute or scale channel blocks in a downstream weight matrix."""

    with torch.no_grad():
        if isinstance(consumer, nn.Conv2d):
            if consumer.groups != 1:
                raise ValueError("grouped downstream convolutions are not supported")
            if permutation:
                consumer.weight.copy_(consumer.weight.index_select(1, index_or_scale))
            else:
                scale = index_or_scale.to(consumer.weight).reshape(1, -1, 1, 1)
                consumer.weight.div_(scale)
            return
        if not isinstance(consumer, nn.Linear):
            raise TypeError("consumer must be Linear or Conv2d")
        width = _output_width(producer)
        if consumer.in_features % width:
            raise ValueError("Linear consumer cannot be partitioned by producer width")
        block = consumer.in_features // width
        reshaped = consumer.weight.reshape(consumer.out_features, width, block)
        if permutation:
            consumer.weight.copy_(
                reshaped.index_select(1, index_or_scale).reshape_as(consumer.weight)
            )
        else:
            scale = index_or_scale.to(consumer.weight).reshape(1, width, 1)
            consumer.weight.copy_((reshaped / scale).reshape_as(consumer.weight))


def permute_neurons(
    model: nn.Module,
    permutation: Tensor | None = None,
    *,
    producer: LayerRef | None = None,
    consumer: LayerRef | None = None,
    batch_norm: LayerRef | None = None,
    seed: int = 0,
    inplace: bool = False,
) -> nn.Module:
    """Apply an exact hidden-neuron/channel permutation.

    For a ResNet, automatic targeting selects ``conv1/bn1/conv2`` inside a
    residual block, avoiding the identity branch.  MLP/CNN targets select the
    first compatible feed-forward pair.
    """

    target = _resolve_pair(
        model,
        producer,
        consumer,
        batch_norm,
        prefer_residual_inner=True,
    )
    transformed = model if inplace else deepcopy(model)
    producer_module = _get_module(transformed, target.producer)
    consumer_module = _get_module(transformed, target.consumer)
    bn_module = _get_module(transformed, target.batch_norm)
    assert isinstance(producer_module, (nn.Linear, nn.Conv2d))
    assert isinstance(consumer_module, (nn.Linear, nn.Conv2d))
    if bn_module is not None and not isinstance(bn_module, _BatchNorm):
        raise TypeError("resolved batch_norm is not BatchNorm")
    permutation = _validated_permutation(
        permutation,
        _output_width(producer_module),
        seed=seed,
        device=producer_module.weight.device,
    )
    _permute_producer_(producer_module, permutation)
    if isinstance(bn_module, _BatchNorm):
        bn_device = (
            bn_module.running_mean.device
            if bn_module.running_mean is not None
            else producer_module.weight.device
        )
        _permute_bn_(bn_module, permutation.to(bn_device))
    _transform_consumer_inputs_(
        consumer_module,
        producer_module,
        permutation.to(consumer_module.weight.device),
        permutation=True,
    )
    return transformed


def relu_rescale(
    model: nn.Module,
    alpha: float,
    *,
    producer: LayerRef | None = None,
    consumer: LayerRef | None = None,
    inplace: bool = False,
) -> nn.Module:
    """Compensated positive ReLU scaling ``(alpha, 1/alpha)``."""

    alpha = float(alpha)
    if not torch.isfinite(torch.tensor(alpha)) or alpha <= 0:
        raise ValueError("alpha must be finite and strictly positive")
    target = _resolve_pair(
        model,
        producer,
        consumer,
        None,
        prefer_residual_inner=False,
    )
    if target.batch_norm is not None:
        raise ValueError("ReLU compensated scaling is only defined here without BatchNorm")
    transformed = model if inplace else deepcopy(model)
    producer_module = _get_module(transformed, target.producer)
    consumer_module = _get_module(transformed, target.consumer)
    assert isinstance(producer_module, (nn.Linear, nn.Conv2d))
    assert isinstance(consumer_module, (nn.Linear, nn.Conv2d))
    scales = torch.full(
        (_output_width(producer_module),),
        alpha,
        device=producer_module.weight.device,
        dtype=producer_module.weight.dtype,
    )
    with torch.no_grad():
        producer_module.weight.mul_(scales.reshape(-1, *([1] * (producer_module.weight.ndim - 1))))
        if producer_module.bias is not None:
            producer_module.bias.mul_(scales.to(producer_module.bias))
    _transform_consumer_inputs_(
        consumer_module,
        producer_module,
        scales.to(consumer_module.weight),
        permutation=False,
    )
    return transformed


def _find_conv_bn(model: nn.Module) -> tuple[str, str]:
    modules = dict(model.named_modules())
    named = list(model.named_modules())
    for index, (conv_name, conv) in enumerate(named):
        if not isinstance(conv, nn.Conv2d):
            continue
        sibling = _matching_sibling_bn(conv_name, conv, modules)
        if sibling is not None:
            return conv_name, sibling
        for bn_name, batch_norm in named[index + 1 :]:
            if isinstance(batch_norm, _BatchNorm):
                if batch_norm.num_features == conv.out_channels:
                    return conv_name, bn_name
                break
            if isinstance(batch_norm, (nn.Conv2d, nn.Linear)):
                break
    raise ValueError("could not find a Conv2d followed by compatible BatchNorm")


def bn_consistent_rescale(
    model: nn.Module,
    alpha: float,
    *,
    conv: LayerRef | None = None,
    batch_norm: LayerRef | None = None,
    inplace: bool = False,
) -> nn.Module:
    """Scale a convolution and transform BN state to preserve eval logits.

    Given positive ``alpha``, running mean/variance are scaled by ``alpha`` and
    ``alpha**2``.  Gamma receives the exact epsilon correction, so this remains
    a true symmetry even when BatchNorm's numerical epsilon is non-negligible.
    """

    alpha = float(alpha)
    if not torch.isfinite(torch.tensor(alpha)) or alpha <= 0:
        raise ValueError("alpha must be finite and strictly positive")
    conv_name = _name_of(model, conv)
    bn_name = _name_of(model, batch_norm)
    if conv_name is None and bn_name is None:
        conv_name, bn_name = _find_conv_bn(model)
    elif conv_name is None or bn_name is None:
        raise ValueError("conv and batch_norm must be supplied together")
    transformed = model if inplace else deepcopy(model)
    conv_module = _get_module(transformed, conv_name)
    bn_module = _get_module(transformed, bn_name)
    if not isinstance(conv_module, nn.Conv2d) or not isinstance(bn_module, _BatchNorm):
        raise TypeError("conv/batch_norm references have incorrect module types")
    if conv_module.out_channels != bn_module.num_features:
        raise ValueError("Conv2d and BatchNorm widths differ")
    if not bn_module.affine or not bn_module.track_running_stats:
        raise ValueError("exact BN eval rescaling requires affine tracked BatchNorm")
    if bn_module.running_mean is None or bn_module.running_var is None:
        raise ValueError("BatchNorm running statistics are unavailable")

    with torch.no_grad():
        original_var = bn_module.running_var.detach().clone()
        conv_scale = torch.full(
            (conv_module.out_channels,),
            alpha,
            dtype=conv_module.weight.dtype,
            device=conv_module.weight.device,
        )
        conv_module.weight.mul_(conv_scale.reshape(-1, 1, 1, 1))
        if conv_module.bias is not None:
            conv_module.bias.mul_(conv_scale.to(conv_module.bias))

        bn_module.running_mean.mul_(alpha)
        bn_module.running_var.mul_(alpha**2)
        # gamma' = gamma sqrt(alpha^2 var + eps)/(alpha sqrt(var + eps))
        variance = original_var.to(device="cpu").to(dtype=torch.float64)
        correction = torch.sqrt(alpha**2 * variance + bn_module.eps) / (
            alpha * torch.sqrt(variance + bn_module.eps)
        )
        bn_module.weight.mul_(correction.to(bn_module.weight))
        # beta is already the desired post-normalization offset.
    return transformed


# Frozen-plan terminology and explicit in-place conveniences.
permuted_neurons = permute_neurons
compensated_relu_rescale = relu_rescale
rescale_relu = relu_rescale
rescale_bn_consistent = bn_consistent_rescale


def permute_neurons_(model: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
    kwargs["inplace"] = True
    return permute_neurons(model, *args, **kwargs)


def relu_rescale_(model: nn.Module, alpha: float, **kwargs: Any) -> nn.Module:
    kwargs["inplace"] = True
    return relu_rescale(model, alpha, **kwargs)


def bn_consistent_rescale_(model: nn.Module, alpha: float, **kwargs: Any) -> nn.Module:
    kwargs["inplace"] = True
    return bn_consistent_rescale(model, alpha, **kwargs)


__all__ = [
    "SymmetryTarget",
    "bn_consistent_rescale",
    "bn_consistent_rescale_",
    "compensated_relu_rescale",
    "permute_neurons",
    "permute_neurons_",
    "permuted_neurons",
    "relu_rescale",
    "relu_rescale_",
    "rescale_bn_consistent",
    "rescale_relu",
]
