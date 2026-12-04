"""CNN seed from the thesis roadmap, kept static throughout Phase 1."""

from __future__ import annotations

from itertools import pairwise

from neurodev.core.specs import ArchitectureSpec, ConnectionSpec, ModuleSpec


def build_cnn_seed_architecture(*, num_classes: int = 10) -> ArchitectureSpec:
    names = (
        "conv_1",
        "relu_1",
        "conv_2",
        "relu_2",
        "pool",
        "flatten",
        "linear_1",
        "relu_3",
        "classifier",
    )
    modules = (
        ModuleSpec(
            module_id="conv_1",
            module_type="Conv2d",
            input_shape=(1, 28, 28),
            output_shape=(32, 26, 26),
            child_ids=("relu_1",),
            parameter_names=("conv_1.weight", "conv_1.bias"),
            attributes=(
                ("in_channels", 1),
                ("out_channels", 32),
                ("kernel_size", 3),
                ("stride", 1),
                ("padding", 0),
            ),
        ),
        ModuleSpec(
            module_id="relu_1",
            module_type="ReLU",
            input_shape=(32, 26, 26),
            output_shape=(32, 26, 26),
            activation="relu",
            parent_ids=("conv_1",),
            child_ids=("conv_2",),
        ),
        ModuleSpec(
            module_id="conv_2",
            module_type="Conv2d",
            input_shape=(32, 26, 26),
            output_shape=(64, 24, 24),
            parent_ids=("relu_1",),
            child_ids=("relu_2",),
            parameter_names=("conv_2.weight", "conv_2.bias"),
            attributes=(
                ("in_channels", 32),
                ("out_channels", 64),
                ("kernel_size", 3),
                ("stride", 1),
                ("padding", 0),
            ),
        ),
        ModuleSpec(
            module_id="relu_2",
            module_type="ReLU",
            input_shape=(64, 24, 24),
            output_shape=(64, 24, 24),
            activation="relu",
            parent_ids=("conv_2",),
            child_ids=("pool",),
        ),
        ModuleSpec(
            module_id="pool",
            module_type="MaxPool2d",
            input_shape=(64, 24, 24),
            output_shape=(64, 12, 12),
            parent_ids=("relu_2",),
            child_ids=("flatten",),
            attributes=(("kernel_size", 2), ("stride", 2)),
        ),
        ModuleSpec(
            module_id="flatten",
            module_type="Flatten",
            input_shape=(64, 12, 12),
            output_shape=(9_216,),
            parent_ids=("pool",),
            child_ids=("linear_1",),
            attributes=(("start_dim", 1),),
        ),
        ModuleSpec(
            module_id="linear_1",
            module_type="Linear",
            input_shape=(9_216,),
            output_shape=(128,),
            parent_ids=("flatten",),
            child_ids=("relu_3",),
            parameter_names=("linear_1.weight", "linear_1.bias"),
            attributes=(("in_features", 9_216), ("out_features", 128)),
        ),
        ModuleSpec(
            module_id="relu_3",
            module_type="ReLU",
            input_shape=(128,),
            output_shape=(128,),
            activation="relu",
            parent_ids=("linear_1",),
            child_ids=("classifier",),
        ),
        ModuleSpec(
            module_id="classifier",
            module_type="Linear",
            input_shape=(128,),
            output_shape=(num_classes,),
            parent_ids=("relu_3",),
            parameter_names=("classifier.weight", "classifier.bias"),
            attributes=(("in_features", 128), ("out_features", num_classes)),
        ),
    )
    return ArchitectureSpec(
        architecture_id="cnn_seed_fmnist_v1",
        family="cnn",
        input_shape=(1, 28, 28),
        output_shape=(num_classes,),
        modules=modules,
        connections=tuple(
            ConnectionSpec(source_id=source, target_id=target)
            for source, target in pairwise(names)
        ),
    )

