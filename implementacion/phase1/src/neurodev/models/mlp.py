"""Especificaciones canónicas de los MLP small y large."""

from __future__ import annotations

from itertools import pairwise

from neurodev.core.specs import ArchitectureSpec, ConnectionSpec, ModuleSpec

VARIANTS: dict[str, tuple[int, ...]] = {
    "small": (128, 64),
    "large": (512, 256),
}


def build_mlp_architecture(
    variant: str,
    *,
    input_features: int = 784,
    num_classes: int = 10,
    activation: str = "relu",
) -> ArchitectureSpec:
    if variant not in VARIANTS:
        raise ValueError(f"unknown MLP variant {variant!r}; expected one of {sorted(VARIANTS)}")
    if activation != "relu":
        raise ValueError("Phase 1 canonical MLP only supports ReLU")

    hidden = VARIANTS[variant]
    names = ("flatten", "linear_1", "relu_1", "linear_2", "relu_2", "classifier")
    dimensions = (input_features, *hidden, num_classes)
    modules: list[ModuleSpec] = []

    modules.append(
        ModuleSpec(
            module_id="flatten",
            module_type="Flatten",
            input_shape=(1, 28, 28),
            output_shape=(input_features,),
            child_ids=("linear_1",),
            attributes=(("start_dim", 1),),
        )
    )

    linear_names = ("linear_1", "linear_2", "classifier")
    relu_names = ("relu_1", "relu_2")
    for index, linear_name in enumerate(linear_names):
        input_size = dimensions[index]
        output_size = dimensions[index + 1]
        previous = names[names.index(linear_name) - 1]
        is_classifier = linear_name == "classifier"
        following = () if is_classifier else (relu_names[index],)
        modules.append(
            ModuleSpec(
                module_id=linear_name,
                module_type="Linear",
                input_shape=(input_size,),
                output_shape=(output_size,),
                parent_ids=(previous,),
                child_ids=following,
                parameter_names=(f"{linear_name}.weight", f"{linear_name}.bias"),
                attributes=(("in_features", input_size), ("out_features", output_size)),
            )
        )
        if not is_classifier:
            relu_name = relu_names[index]
            next_linear = linear_names[index + 1]
            modules.append(
                ModuleSpec(
                    module_id=relu_name,
                    module_type="ReLU",
                    input_shape=(output_size,),
                    output_shape=(output_size,),
                    activation=activation,
                    parent_ids=(linear_name,),
                    child_ids=(next_linear,),
                )
            )

    ordered_modules = tuple(sorted(modules, key=lambda module: names.index(module.module_id)))
    connections = tuple(
        ConnectionSpec(source_id=source, target_id=target)
        for source, target in pairwise(names)
    )
    return ArchitectureSpec(
        architecture_id=f"mlp_{variant}_fmnist_v1",
        family="mlp",
        input_shape=(1, 28, 28),
        output_shape=(num_classes,),
        modules=ordered_modules,
        connections=connections,
    )
