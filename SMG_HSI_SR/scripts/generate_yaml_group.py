#!/usr/bin/env python3

from __future__ import annotations

import copy
import datetime
import itertools
import re
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML


# ========================== edit here ==========================
@dataclass
class DatasetTemplate:
    data_set_root_path: str = "/home/wushuang/papers/datasets/"
    dataset_name: str = "Pavia"


@dataclass
class NetworkTemplate:
    backbone_size: str = "base"
    backbone_title: str = "HyperSIGMA"
    backbone_weight_path: str = "/home/wushuang/papers/SMGuideSR/HyperSIGMA_pth"
    num_tokens: int = 100
    f_dim: int = 128
    freeze_backbone: bool = True
    backbone_eval: bool = True
    load_backbone: bool = True
    use_sspm: bool = False
    fusion: bool = True
    patch_size: int = 1
    tune_layer: list[int] = field(default_factory=lambda: [2, 5, 8, 11])

    use_bridge_adapter: bool = False
    bridge_alpha_spat: float = 1.0
    bridge_alpha_spec: float = 0.15
    bridge_init_scale_spat: float = 0.1
    bridge_init_scale_spec: float = 0.1

    use_lora: bool = False
    lora_alpha: float = 8.0
    lora_rank: int = 4

    enable_sr: bool = True
    enable_um: bool = False
    use_um_guide: bool = False

    use_post_um_guide: bool = False
    post_guide_use_film: bool = False
    post_guide_use_spade: bool = False
    post_guide_use_cross_attn: bool = False
    post_guide_use_endmember_attn: bool = False
    post_guide_use_spatial_gate: bool = False
    post_guide_use_gate: bool = False
    post_guide_gate_init: float = 1.0
    post_endmember_warmup_epochs: int = 0
    post_endmember_warmup_type: str = 'linear'
    post_endmember_res_scale_init: float = 1.0

    use_pre_um_guide: bool = False
    pre_guide_use_spat_film: bool = False
    pre_guide_use_spat_spade: bool = False
    pre_guide_use_endmember_attn: bool = False
    pre_guide_use_gate: bool = False
    pre_guide_gate_init: float = 1.0
    pre_endmember_warmup_epochs: int = 0
    pre_endmember_warmup_type: str = 'linear'
    pre_endmember_res_scale_init: float = 1.0

    guide_detach_um: bool = False
    detach_um_backbone: bool = True

    um_input: str = "lr"
    n_end: int = 10


@dataclass
class TestingTemplate:
    gpu_memory_test: bool = False
    set_visdom: bool = False
    set_scalar: bool = True
    set_guide: bool = True
    use_cpu_test: bool = False


@dataclass
class TrainingTemplate:
    n_scale: int = 4
    maxEpochs: int = 60
    batchsize: int = 8
    device: str = "cuda:0"
    lr: float = 1e-4
    lr_ratio_stage2: float = 0.05
    weight_decay: float = 1e-4
    adapter_lr: float = 1e-5
    adapter_weight_decay: float = 1e-8
    lora_lr: float = 1e-5
    lora_weight_decay: float = 1e-8
    neck_lr: float = 1.5e-4
    neck_weight_decay: float = 1e-4
    lr_policy: str = "plateau"
    lr_decay_gamma: float = 0.5
    lr_decay_patience: int = 10
    seed: int = 3407
    use_multi_gpu: bool = False
    test_freq: int = 1
    if_save_epoch: bool = False
    save_epoch_freq: int = 5
    um_lr: float = 1e-4
    um_weight_decay: float = 1e-4
    um_lr_ratio_stage2: float = 0.05
    tune_um_in_stage2: bool = False
    um_loss_weight: float = 1.0
    sr_loss_weight: float = 1.0
    um_recon_w: float = 1.0
    um_sparse_w: float = 1e-3
    um_endmember_tv_w: float = 1e-4
    um_aux_hr_w: float = 0.0
    um_abundance_consistency_w: float = 0.0
    um_hr_branch: bool = False
    um_hr_loss_w: float = 1.0
    use_quarter_hr_consistency: bool = False
    quarter_hr_patch_size: int = 16
    use_uncertainty_weighting: bool = False
    pre_epoch: int = 0
    load_pre: bool = False
    load_pre_path: str = None


@dataclass
class YamlTemplate:
    Dataset: DatasetTemplate = field(default_factory=DatasetTemplate)
    Network: NetworkTemplate = field(default_factory=NetworkTemplate)
    Testing: TestingTemplate = field(default_factory=TestingTemplate)
    Training: TrainingTemplate = field(default_factory=TrainingTemplate)


@dataclass(frozen=True)
class FieldRef:
    path: str

    def __str__(self) -> str:
        return self.path


class FieldTemplateMixin:
    __field_prefix__: str = ""

    def __post_init__(self) -> None:
        for current_field in fields(self):
            object.__setattr__(self, current_field.name, FieldRef(f"{self.__field_prefix__}.{current_field.name}"))


@dataclass
class DatasetFields(FieldTemplateMixin, DatasetTemplate):
    __field_prefix__ = "Dataset"


@dataclass
class NetworkFields(FieldTemplateMixin, NetworkTemplate):
    __field_prefix__ = "Network"


@dataclass
class TestingFields(FieldTemplateMixin, TestingTemplate):
    __field_prefix__ = "Testing"


@dataclass
class TrainingFields(FieldTemplateMixin, TrainingTemplate):
    __field_prefix__ = "Training"


@dataclass
class FieldPaths:
    Dataset: DatasetFields = field(default_factory=DatasetFields)
    Network: NetworkFields = field(default_factory=NetworkFields)
    Testing: TestingFields = field(default_factory=TestingFields)
    Training: TrainingFields = field(default_factory=TrainingFields)


DATASETS = ["OHID-1-2", "Houston", "Pavia"]
SCALE = 4
TITLE = "stage-1-back"
SEEDS = [42, 2026, 3407]
DATASET_SR_LOSS_WEIGHT = {
    "OHID-1-2": 3.0,
    "Houston": 2.0,
    "Pavia": 1.0,
}

BOOL_GROUP_TOKEN_STYLE = "dash"
STEM_TOKEN_SEPARATOR = "--"

TEMPLATE = YamlTemplate()
TEMPLATE.Training.n_scale = SCALE
TEMPLATE.Training.weight_decay = 1e-4
TEMPLATE.Training.neck_weight_decay = 1e-4

# 固定当前主线：post-cross + detach=False，不再把这些固定项写进 case，避免文件名冗长。

Fields = FieldPaths()

VARIATION_MODE = "cases"
GRID_VARIABLES = {}
CASE_GROUP = "A"

CASE_FIELDS = [
    Fields.Training.n_scale
]

CASE_VALUE_ROWS_BY_GROUP = {
    "A": [
            [4]
    ],
}

CASE_VALUE_ROWS = CASE_VALUE_ROWS_BY_GROUP[CASE_GROUP]

NAME_ALIASES = {
    Fields.Network.bridge_alpha_spat: "alpha_spat",
    Fields.Network.bridge_alpha_spec: "alpha_spec",
    Fields.Network.bridge_init_scale_spat: "init_scale_spat",
    Fields.Network.bridge_init_scale_spec: "init_scale_spec",
    Fields.Network.guide_detach_um: "gdet",
    Fields.Network.use_bridge_adapter: "bridge",
    Fields.Network.use_um_guide: "umguide",
    Fields.Network.use_post_um_guide: "post_guide",
    Fields.Network.post_guide_use_film: "film",
    Fields.Network.post_guide_use_spade: "spade",
    Fields.Network.post_guide_use_cross_attn: "cross",
    Fields.Network.post_guide_use_endmember_attn: "endattn",
    Fields.Network.post_guide_use_spatial_gate: "sgate",
    Fields.Network.post_guide_use_gate: "post_gate",
    Fields.Network.post_guide_gate_init: "post_ginit",
    Fields.Network.post_endmember_warmup_epochs: "post_endwarm_ep",
    Fields.Network.post_endmember_warmup_type: "post_endwarm_type",
    Fields.Network.post_endmember_res_scale_init: "post_endrscale",
    Fields.Network.use_pre_um_guide: "pre_guide",
    Fields.Network.pre_guide_use_spat_film: "spat_film",
    Fields.Network.pre_guide_use_spat_spade: "spat_spade",
    Fields.Network.pre_guide_use_endmember_attn: "pre_endattn",
    Fields.Network.pre_guide_use_gate: "pre_gate",
    Fields.Network.pre_guide_gate_init: "pre_ginit",
    Fields.Network.pre_endmember_warmup_epochs: "pre_endwarm_ep",
    Fields.Network.pre_endmember_warmup_type: "pre_endwarm_type",
    Fields.Network.pre_endmember_res_scale_init: "pre_endrscale",
    Fields.Training.seed: "seed",
    Fields.Training.load_pre: "loadpre",
    Fields.Training.load_pre_path: "prepath",
}

NAMING_BOOL_GROUPS = {
    "post_guide": {
        "alias": "post_guide",
        "parent": Fields.Network.use_post_um_guide,
        "children": [
            Fields.Network.post_guide_use_film,
            Fields.Network.post_guide_use_spade,
            Fields.Network.post_guide_use_cross_attn,
            Fields.Network.post_guide_use_endmember_attn,
            Fields.Network.post_guide_use_spatial_gate,
        ],
    },
    "pre_guide": {
        "alias": "pre_guide",
        "parent": Fields.Network.use_pre_um_guide,
        "children": [
            Fields.Network.pre_guide_use_spat_film,
            Fields.Network.pre_guide_use_spat_spade,
            Fields.Network.pre_guide_use_endmember_attn,
        ],
    },
}


yaml = YAML()
yaml.indent(mapping=2, sequence=4, offset=2)
yaml.preserve_quotes = True


def set_nested_attr(obj: Any, dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        obj = getattr(obj, part)
    setattr(obj, parts[-1], value)


def get_nested_attr(obj: Any, dotted_key: str) -> Any:
    parts = dotted_key.split(".")
    for part in parts:
        obj = getattr(obj, part)
    return obj


def dataclass_to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return {field.name: dataclass_to_dict(getattr(obj, field.name)) for field in fields(obj)}
    if isinstance(obj, list):
        return [dataclass_to_dict(item) for item in obj]
    return copy.deepcopy(obj)


def normalize_key(key: Any) -> str:
    if isinstance(key, FieldRef):
        return key.path
    if isinstance(key, str):
        return key
    raise TypeError(f"Unsupported key type: {type(key)!r}")


def normalize_mapping_keys(mapping: dict[Any, Any]) -> dict[str, Any]:
    return {normalize_key(key): value for key, value in mapping.items()}


def normalize_naming_bool_groups(groups: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    normalized: dict[str, dict[str, Any]] = {}
    for group_name, group in groups.items():
        normalized[group_name] = {
            "alias": group["alias"],
            "parent": normalize_key(group["parent"]),
            "children": [normalize_key(path) for path in group["children"]],
        }
    return normalized


NAME_ALIASES = normalize_mapping_keys(NAME_ALIASES)
NAMING_BOOL_GROUPS = normalize_naming_bool_groups(NAMING_BOOL_GROUPS)


def build_cases_from_matrix(case_fields: list[Any], case_value_rows: list[list[Any]]) -> list[dict[str, Any]]:
    if not case_fields:
        raise ValueError("CASE_FIELDS is empty.")
    if not case_value_rows:
        raise ValueError("CASE_VALUE_ROWS is empty.")

    normalized_fields = [normalize_key(field_ref) for field_ref in case_fields]
    normalized_cases: list[dict[str, Any]] = []
    for row_index, row_values in enumerate(case_value_rows, start=1):
        if len(row_values) != len(normalized_fields):
            raise ValueError(
                f"CASE_VALUE_ROWS row {row_index} has length {len(row_values)}, "
                f"but CASE_FIELDS has length {len(normalized_fields)}."
            )
        normalized_cases.append(dict(zip(normalized_fields, row_values)))
    return normalized_cases


def build_variation_cases() -> tuple[list[dict[str, Any]], list[str]]:
    if VARIATION_MODE == "grid":
        if not GRID_VARIABLES:
            raise ValueError("GRID_VARIABLES is empty.")
        normalized_grid = normalize_mapping_keys(GRID_VARIABLES)
        varying_keys = list(normalized_grid.keys())
        value_lists = [normalized_grid[key] for key in varying_keys]
        cases = [dict(zip(varying_keys, values)) for values in itertools.product(*value_lists)]
        return cases, varying_keys

    if VARIATION_MODE == "cases":
        normalized_cases = build_cases_from_matrix(CASE_FIELDS, CASE_VALUE_ROWS)
        varying_keys: list[str] = []
        for normalized_case in normalized_cases:
            for key in normalized_case:
                if key not in varying_keys:
                    varying_keys.append(key)
        return normalized_cases, varying_keys

    raise ValueError(f"Unsupported VARIATION_MODE: {VARIATION_MODE}")


def assign_devices(cases: list[dict[str, Any]]) -> None:
    cuda0_count = len(cases) // 2
    for index, case in enumerate(cases):
        case["Training.device"] = "cuda:0" if index < cuda0_count else "cuda:1"


def format_value_for_name(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return f"{value:.10g}"
    text = str(value).strip()
    text = text.replace("/", "_").replace(" ", "_")
    return text


def sanitize_token(text: str) -> str:
    text = re.sub(r"[^A-Za-z0-9._()\-\[\]{}<>]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("._-")
    return text or "item"


def default_alias(dotted_key: str) -> str:
    alias = dotted_key.split(".")[-1]
    alias = alias.replace("bridge_", "")
    alias = alias.replace("post_guide_use_", "")
    alias = alias.replace("pre_guide_use_", "")
    alias = alias.replace("use_", "")
    return alias


def append_unique(items: list[str], value: str) -> None:
    if value not in items:
        items.append(value)


def format_bool_group_token(prefix: str, aliases: list[str]) -> str:
    joined = "_".join(aliases)
    if BOOL_GROUP_TOKEN_STYLE == "dash":
        return f"{prefix}-{joined}"
    if BOOL_GROUP_TOKEN_STYLE == "paren":
        return f"{prefix}_({joined})"
    if BOOL_GROUP_TOKEN_STYLE == "square":
        return f"{prefix}_[{joined}]"
    if BOOL_GROUP_TOKEN_STYLE == "brace":
        return f"{prefix}_{{{joined}}}"
    if BOOL_GROUP_TOKEN_STYLE == "angle":
        return f"{prefix}_<{joined}>"
    raise ValueError(f"Unsupported BOOL_GROUP_TOKEN_STYLE: {BOOL_GROUP_TOKEN_STYLE}")


def build_filename_tokens(case: dict[str, Any], varying_keys: list[str]) -> list[str]:
    tokens: list[str] = []
    consumed_keys: set[str] = set()
    on_aliases: list[str] = []
    off_aliases: list[str] = []

    for group in NAMING_BOOL_GROUPS.values():
        parent_key = group["parent"]
        child_keys = group["children"]
        related_varying = [key for key in [parent_key, *child_keys] if key in varying_keys]
        if not related_varying:
            continue

        parent_value = bool(case.get(parent_key, get_nested_attr(TEMPLATE, parent_key)))
        group_alias = group["alias"]

        if not parent_value:
            append_unique(off_aliases, group_alias)
            consumed_keys.update(related_varying)
            continue

        varying_children = [child_key for child_key in child_keys if child_key in varying_keys]
        if varying_children:
            all_children_on = all(
                bool(case.get(child_key, get_nested_attr(TEMPLATE, child_key))) for child_key in varying_children
            )
            if all_children_on:
                append_unique(on_aliases, f"{group_alias}_all")
                if parent_key in varying_keys:
                    consumed_keys.add(parent_key)
                consumed_keys.update(varying_children)
                continue

        if parent_key in varying_keys:
            append_unique(on_aliases, group_alias)
            consumed_keys.add(parent_key)

        for child_key in child_keys:
            if child_key not in varying_keys:
                continue
            child_alias = NAME_ALIASES.get(child_key, default_alias(child_key))
            child_value = bool(case.get(child_key, get_nested_attr(TEMPLATE, child_key)))
            if child_value:
                append_unique(on_aliases, child_alias)
            else:
                append_unique(off_aliases, child_alias)
            consumed_keys.add(child_key)

    for key in varying_keys:
        if key in consumed_keys:
            continue
        alias = NAME_ALIASES.get(key, default_alias(key))
        value = case[key]
        if isinstance(value, bool):
            if value:
                append_unique(on_aliases, alias)
            else:
                append_unique(off_aliases, alias)
        else:
            tokens.append(f"{alias}-{format_value_for_name(value)}")

    if on_aliases:
        tokens.insert(0, format_bool_group_token("on", on_aliases))
    if off_aliases:
        insert_at = 1 if on_aliases else 0
        tokens.insert(insert_at, format_bool_group_token("off", off_aliases))

    if not tokens:
        tokens.append("baseline")
    return [sanitize_token(token) for token in tokens]


def build_filename_stem(case: dict[str, Any], varying_keys: list[str], used_stems: set[str]) -> str:
    stem = STEM_TOKEN_SEPARATOR.join(build_filename_tokens(case, varying_keys))
    candidate = stem
    suffix = 2
    while candidate in used_stems:
        candidate = f"{stem}-{suffix:02d}"
        suffix += 1
    used_stems.add(candidate)
    return candidate


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    run_stamp = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')

    cases, varying_keys = build_variation_cases()
    assign_devices(cases)

    seed_key = "Training.seed"
    device_key = "Training.device"
    naming_keys = [key for key in varying_keys if key != seed_key]
    case_assignment_keys = [key for key in varying_keys if key != seed_key]
    if device_key not in case_assignment_keys:
        case_assignment_keys.append(device_key)
    used_stems_per_seed: dict[str, set[str]] = {}
    generated_paths: list[Path] = []

    for dataset_name in DATASETS:
        output_dir = project_root / "config" / dataset_name / f"scale_x{SCALE}" / f"{run_stamp}-{TITLE}"
        output_dir.mkdir(parents=True, exist_ok=True)
        TEMPLATE.Dataset.dataset_name = dataset_name
        TEMPLATE.Training.sr_loss_weight = DATASET_SR_LOSS_WEIGHT[dataset_name]

        for seed_value in SEEDS:
            seed_dir = output_dir / f"seed-{int(seed_value)}"
            seed_dir.mkdir(parents=True, exist_ok=True)
            used_stems = used_stems_per_seed.setdefault(f"{dataset_name}-{int(seed_value)}", set())

            for case in cases:
                config_template = copy.deepcopy(TEMPLATE)
                for dotted_key in case_assignment_keys:
                    if dotted_key in case:
                        set_nested_attr(config_template, dotted_key, case[dotted_key])
                config_template.Training.seed = int(seed_value)
                config_template.Dataset.dataset_name = dataset_name

                config_data = dataclass_to_dict(config_template)
                naming_case = {key: case[key] for key in naming_keys if key in case}
                stem = build_filename_stem(naming_case, naming_keys, used_stems)
                output_path = seed_dir / f"{stem}.yaml"
                with output_path.open("w", encoding="utf-8") as file:
                    yaml.dump(config_data, file)
                generated_paths.append(output_path)

    print(f"Generated {len(generated_paths)} YAML files")
    for path in generated_paths:
        print(path.relative_to(project_root).as_posix())


if __name__ == "__main__":
    main()
