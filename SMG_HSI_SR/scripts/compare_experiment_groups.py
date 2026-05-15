import argparse
import os

import pandas as pd

from postprocess_metrics import (
    build_significance_table,
    build_summary_with_markers,
    dataframe_to_markdown,
    filter_core_metrics,
    get_significance_label,
    prepare_numeric_metrics,
    read_metrics,
    significance_table_to_html,
)


def parse_group_spec(spec):
    if "=" not in spec:
        raise ValueError(f"无效 group 规格: {spec}")
    label, payload = spec.split("=", 1)
    if "::" in payload:
        root_dir, experiment = payload.split("::", 1)
        experiment = experiment.strip() or None
    else:
        root_dir, experiment = payload, None
    label = label.strip()
    root_dir = root_dir.strip()
    if not label or not root_dir:
        raise ValueError(f"无效 group 规格: {spec}")
    return label, root_dir, experiment


def select_experiment_row(dataframe, experiment_name):
    exp_col = "experiment" if "experiment" in dataframe.columns else dataframe.columns[0]
    if experiment_name:
        matched = dataframe[dataframe[exp_col] == experiment_name]
        if matched.empty:
            raise ValueError(f"未找到实验 `{experiment_name}`")
        if len(matched) > 1:
            raise ValueError(f"实验 `{experiment_name}` 存在重复行")
        return matched.iloc[0], exp_col

    if len(dataframe) != 1:
        experiments = ", ".join(str(item) for item in dataframe[exp_col].tolist())
        raise ValueError(f"请显式指定实验名，可选: {experiments}")
    return dataframe.iloc[0], exp_col


def load_group_rows(label, root_dir, experiment_name):
    if not os.path.isdir(root_dir):
        raise FileNotFoundError(f"目录不存在: {root_dir}")

    seed_dirs = sorted(
        path for path in (
            os.path.join(root_dir, item) for item in os.listdir(root_dir)
        )
        if os.path.isdir(path) and os.path.basename(path).startswith("seed-")
    )
    if not seed_dirs:
        raise ValueError(f"未找到 seed-* 子目录: {root_dir}")

    rows = []
    for seed_dir in seed_dirs:
        md_path = os.path.join(seed_dir, "best_metrics.md")
        if not os.path.exists(md_path):
            continue
        dataframe = read_metrics(md_path)
        row, exp_col = select_experiment_row(dataframe, experiment_name)
        record = row.to_dict()
        record["seed"] = os.path.basename(seed_dir)
        record[exp_col] = label
        rows.append(record)

    if not rows:
        raise ValueError(f"目录中没有可用 best_metrics.md: {root_dir}")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Compare experiments across different checkpoint groups.")
    parser.add_argument(
        "--group",
        action="append",
        required=True,
        help="格式: label=root_dir 或 label=root_dir::experiment_name，可重复传入",
    )
    parser.add_argument("--baseline", required=True, help="baseline 的 label")
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=["mpsnr", "mssim", "mcc", "mrmse", "msam", "mergas"],
        help="需要统计的指标名列表",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="输出目录，脚本会写入 summary_metrics.md 和 merged_metrics.csv",
    )
    args = parser.parse_args()

    dataframes = []
    for spec in args.group:
        label, root_dir, experiment_name = parse_group_spec(spec)
        dataframes.append(load_group_rows(label, root_dir, experiment_name))

    all_df = pd.concat(dataframes, ignore_index=True)
    exp_col = "experiment" if "experiment" in all_df.columns else all_df.columns[0]
    all_df, metric_cols = prepare_numeric_metrics(all_df, exp_col)
    metric_cols = filter_core_metrics(metric_cols, args.metrics)

    summary = (
        all_df.groupby(exp_col, dropna=False)[metric_cols]
        .agg(["mean", "std"])
        .sort_index()
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    significance = build_significance_table(all_df, exp_col, metric_cols, args.baseline)
    summary_display = build_summary_with_markers(summary, significance, args.baseline, metric_cols)

    os.makedirs(args.output, exist_ok=True)
    summary_path = os.path.join(args.output, "summary_metrics.md")
    csv_path = os.path.join(args.output, "merged_metrics.csv")

    all_df.to_csv(csv_path, index=False)
    with open(summary_path, "w", encoding="utf-8") as file:
        file.write("# Metrics Summary\n\n")
        file.write(f"- groups: {', '.join(args.group)}\n")
        file.write(f"- baseline: {args.baseline}\n")
        file.write(f"- metrics: {', '.join(metric_cols)}\n\n")
        file.write("## Mean ± Std by Experiment\n\n")
        file.write("说明：`↑*` 表示相对 baseline 显著更优，`↓*` 表示相对 baseline 显著更差。\n\n")
        file.write(dataframe_to_markdown(summary_display, include_index=True, float_digits=6))
        file.write("\n\n## Baseline Significance Test\n\n")
        file.write("说明：跨目录按相同 seed 对齐后做配对 t 检验。\n\n")
        if significance.empty:
            file.write("无可用显著性结果（可能只有 baseline 或有效 seed 数不足）。\n")
        else:
            display_table = significance.copy()
            display_table["significance_label"] = display_table.apply(
                lambda row: get_significance_label(
                    row["metric"],
                    row["delta_experiment_minus_baseline"],
                    row["p_value"],
                ),
                axis=1,
            )
            file.write(significance_table_to_html(display_table, metric_cols))

    print(f"summary saved to {summary_path}")
    print(f"merged csv saved to {csv_path}")


if __name__ == "__main__":
    main()
