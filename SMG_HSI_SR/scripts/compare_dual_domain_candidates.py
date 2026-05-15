#!/usr/bin/env python3

import argparse
import os
from collections import defaultdict

import pandas as pd

from compare_experiment_groups import load_group_rows, parse_group_spec
from postprocess_metrics import filter_core_metrics, prepare_numeric_metrics


HIGHER_IS_BETTER = {"mpsnr", "mssim", "mcc"}
DEFAULT_METRICS = ["mpsnr", "mssim", "mcc", "mrmse", "msam", "mergas"]


def parse_dataset_group_spec(spec):
    if ":" not in spec:
        raise ValueError(f"无效 group 规格: {spec}")
    dataset, payload = spec.split(":", 1)
    dataset = dataset.strip()
    if not dataset:
        raise ValueError(f"无效 dataset 名: {spec}")
    label, root_dir, experiment_name = parse_group_spec(payload)
    return dataset, label, root_dir, experiment_name


def parse_dataset_baseline_spec(spec):
    if ":" not in spec:
        raise ValueError(f"无效 baseline 规格: {spec}")
    dataset, label = spec.split(":", 1)
    dataset = dataset.strip()
    label = label.strip()
    if not dataset or not label:
        raise ValueError(f"无效 baseline 规格: {spec}")
    return dataset, label


def directional_delta(metric, candidate, baseline):
    if metric in HIGHER_IS_BETTER:
        return candidate - baseline
    return baseline - candidate


def relative_gain(metric, candidate, baseline):
    raw_delta = directional_delta(metric, candidate, baseline)
    denom = max(abs(float(baseline)), 1e-8)
    return raw_delta / denom


def build_dataset_summary(dataset_name, group_specs, metrics):
    dataframes = []
    for label, root_dir, experiment_name in group_specs:
        dataframes.append(load_group_rows(label, root_dir, experiment_name))

    all_df = pd.concat(dataframes, ignore_index=True)
    exp_col = "experiment" if "experiment" in all_df.columns else all_df.columns[0]
    all_df, metric_cols = prepare_numeric_metrics(all_df, exp_col)
    metric_cols = filter_core_metrics(metric_cols, metrics)
    summary = (
        all_df.groupby(exp_col, dropna=False)[metric_cols]
        .agg(["mean", "std"])
        .sort_index()
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.index.name = "label"
    return dataset_name, summary.reset_index(), metric_cols


def format_metric(mean_value, std_value):
    if pd.isna(std_value):
        return f"{mean_value:.4f}"
    return f"{mean_value:.4f} ± {std_value:.4f}"


def dataframe_to_markdown_simple(dataframe):
    headers = list(dataframe.columns)
    rows = []
    for _, row in dataframe.iterrows():
        rows.append([str(row[col]) for col in headers])

    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join("---" for _ in headers) + " |"
    body_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, separator_line] + body_lines)


def main():
    parser = argparse.ArgumentParser(description="Compare shared candidates across multiple datasets.")
    parser.add_argument(
        "--group",
        action="append",
        required=True,
        help="格式: Dataset:label=root_dir 或 Dataset:label=root_dir::experiment_name，可重复传入",
    )
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        help="格式: Dataset:label，可重复传入",
    )
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=DEFAULT_METRICS,
        help="需要统计的指标名列表",
    )
    parser.add_argument("--output", required=True, help="输出目录")
    args = parser.parse_args()

    grouped_specs = defaultdict(list)
    for spec in args.group:
        dataset, label, root_dir, experiment_name = parse_dataset_group_spec(spec)
        grouped_specs[dataset].append((label, root_dir, experiment_name))

    baselines = {}
    for spec in args.baseline:
        dataset, label = parse_dataset_baseline_spec(spec)
        baselines[dataset] = label

    dataset_summaries = {}
    metric_cols = None
    for dataset_name, group_specs in grouped_specs.items():
        _, summary_df, metric_cols = build_dataset_summary(dataset_name, group_specs, args.metrics)
        dataset_summaries[dataset_name] = summary_df

    if not dataset_summaries:
        raise ValueError("没有可用数据集摘要")

    common_labels = None
    for summary_df in dataset_summaries.values():
        labels = set(summary_df["label"].tolist())
        common_labels = labels if common_labels is None else (common_labels & labels)

    if not common_labels:
        raise ValueError("不同数据集之间没有共同候选实验 label")

    rows = []
    for label in sorted(common_labels):
        row = {"label": label}
        all_relative_gains = []
        all_raw_gains = []
        non_degrading = True

        for dataset_name, summary_df in dataset_summaries.items():
            matched = summary_df[summary_df["label"] == label]
            if matched.empty:
                continue
            record = matched.iloc[0]
            row[f"{dataset_name}_present"] = True
            for metric in metric_cols:
                mean_key = f"{metric}_mean"
                std_key = f"{metric}_std"
                row[f"{dataset_name}_{metric}_mean"] = float(record[mean_key])
                row[f"{dataset_name}_{metric}_std"] = float(record[std_key])
                row[f"{dataset_name}_{metric}_display"] = format_metric(record[mean_key], record[std_key])

            baseline_label = baselines.get(dataset_name)
            if baseline_label is None:
                continue
            baseline_record = summary_df[summary_df["label"] == baseline_label]
            if baseline_record.empty:
                raise ValueError(f"数据集 {dataset_name} 缺少 baseline `{baseline_label}`")
            baseline_record = baseline_record.iloc[0]
            for metric in metric_cols:
                candidate_mean = float(record[f"{metric}_mean"])
                baseline_mean = float(baseline_record[f"{metric}_mean"])
                raw_gain = directional_delta(metric, candidate_mean, baseline_mean)
                rel_gain = relative_gain(metric, candidate_mean, baseline_mean)
                row[f"{dataset_name}_{metric}_gain"] = raw_gain
                row[f"{dataset_name}_{metric}_rel_gain"] = rel_gain
                all_raw_gains.append(raw_gain)
                all_relative_gains.append(rel_gain)
                if raw_gain < 0:
                    non_degrading = False

        row["all_non_degrading_vs_baseline"] = non_degrading
        row["overall_raw_gain_score"] = sum(all_raw_gains) / len(all_raw_gains) if all_raw_gains else 0.0
        row["overall_rel_gain_score"] = sum(all_relative_gains) / len(all_relative_gains) if all_relative_gains else 0.0
        rows.append(row)

    ranking_df = pd.DataFrame(rows).sort_values(
        by=["all_non_degrading_vs_baseline", "overall_rel_gain_score", "overall_raw_gain_score"],
        ascending=[False, False, False],
    )

    os.makedirs(args.output, exist_ok=True)
    csv_path = os.path.join(args.output, "dual_domain_ranking.csv")
    md_path = os.path.join(args.output, "dual_domain_ranking.md")

    ranking_df.to_csv(csv_path, index=False)

    display_cols = ["label", "all_non_degrading_vs_baseline", "overall_rel_gain_score", "overall_raw_gain_score"]
    for dataset_name in sorted(dataset_summaries.keys()):
        for metric in metric_cols:
            display_cols.append(f"{dataset_name}_{metric}_display")

    display_df = ranking_df[display_cols].copy()
    display_df["overall_rel_gain_score"] = display_df["overall_rel_gain_score"].map(lambda x: f"{x:.6f}")
    display_df["overall_raw_gain_score"] = display_df["overall_raw_gain_score"].map(lambda x: f"{x:.6f}")

    with open(md_path, "w", encoding="utf-8") as file:
        file.write("# Dual-Domain Candidate Ranking\n\n")
        file.write(f"- groups: {', '.join(args.group)}\n")
        if baselines:
            file.write(
                "- baselines: "
                + ", ".join(f"{dataset}:{label}" for dataset, label in sorted(baselines.items()))
                + "\n"
            )
        file.write(f"- metrics: {', '.join(metric_cols)}\n\n")
        file.write(dataframe_to_markdown_simple(display_df))
        file.write("\n")

    print(f"dual-domain ranking saved to {md_path}")
    print(f"dual-domain csv saved to {csv_path}")


if __name__ == "__main__":
    main()
