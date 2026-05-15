import glob
import html
import os
import re
from io import StringIO

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel


HIGHER_IS_BETTER_METRICS = {"mpsnr", "mssim", "mcc"}
LOWER_IS_BETTER_METRICS = {"mrmse", "msam", "mergas"}

def read_metrics(md_path):
    """读取 best_metrics.md 中的 markdown 表格。"""
    with open(md_path, "r", encoding="utf-8") as file:
        lines = [line.strip() for line in file.readlines()]

    table_lines = [line for line in lines if line.startswith("|")]
    if len(table_lines) < 2:
        raise ValueError(f"未在文件中找到有效 markdown 表格: {md_path}")

    content_lines = []
    for line in table_lines:
        if re.match(r"^\|\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?$", line):
            continue
        content_lines.append(line)

    if len(content_lines) < 2:
        raise ValueError(f"表格缺少数据行: {md_path}")

    csv_like = "\n".join(content_lines)
    dataframe = pd.read_csv(StringIO(csv_like), sep="|", engine="python")
    dataframe = dataframe.dropna(axis=1, how="all")
    dataframe.columns = [column.strip() for column in dataframe.columns]
    for column in dataframe.columns:
        if pd.api.types.is_object_dtype(dataframe[column]):
            dataframe[column] = dataframe[column].astype(str).str.strip()
    return dataframe


def dataframe_to_markdown(dataframe, include_index=True, float_digits=6):
    if include_index:
        table_df = dataframe.reset_index()
    else:
        table_df = dataframe.copy()

    headers = [str(column) for column in table_df.columns]
    rows = []
    for _, row in table_df.iterrows():
        values = []
        for value in row.tolist():
            if pd.isna(value):
                values.append("NaN")
            elif isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.{float_digits}g}")
            else:
                values.append(str(value))
        rows.append(values)

    header_line = "| " + " | ".join(headers) + " |"
    align_line = "| " + " | ".join(["---"] * len(headers)) + " |"
    data_lines = ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join([header_line, align_line] + data_lines)


def format_html_value(value, digits=6):
    if pd.isna(value):
        return "NaN"
    if isinstance(value, (float, np.floating)):
        return f"{float(value):.{digits}g}"
    return html.escape(str(value))


def significance_table_to_html(significance, metric_cols):
    if significance.empty:
        return "<p>无可用显著性结果（可能只有 baseline 或有效 seed 数不足）。</p>"

    significance = significance.copy()
    significance["metric"] = pd.Categorical(significance["metric"], categories=metric_cols, ordered=True)
    significance = significance.sort_values(["baseline", "experiment", "metric"]).reset_index(drop=True)

    table_lines = [
        '<table style="border-collapse: collapse; width: 100%;">',
        "  <thead>",
        "    <tr>",
        '      <th style="border: 1px solid #999; padding: 6px;">baseline</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">experiment</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">metric</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">mean_baseline</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">mean_experiment</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">delta</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">n</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">t_stat</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">p_value</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">cohen_d</th>',
        '      <th style="border: 1px solid #999; padding: 6px;">label</th>',
        "    </tr>",
        "  </thead>",
        "  <tbody>",
    ]

    grouped = significance.groupby(["baseline", "experiment"], sort=False)
    for _, group in grouped:
        group = group.reset_index(drop=True)
        rowspan = len(group)
        for index, row in group.iterrows():
            top_border = "3px solid #333" if index == 0 else "1px solid #999"
            table_lines.append("    <tr>")
            if index == 0:
                table_lines.append(
                    f'      <td rowspan="{rowspan}" style="border: 1px solid #999; border-top: {top_border}; padding: 6px; vertical-align: top;">{html.escape(str(row["baseline"]))}</td>'
                )
                table_lines.append(
                    f'      <td rowspan="{rowspan}" style="border: 1px solid #999; border-top: {top_border}; padding: 6px; vertical-align: top;">{html.escape(str(row["experiment"]))}</td>'
                )
            table_lines.append(
                f'      <td style="border: 1px solid #999; border-top: {top_border}; padding: 6px;">{html.escape(str(row["metric"]))}</td>'
            )
            table_lines.append(
                f'      <td style="border: 1px solid #999; border-top: {top_border}; padding: 6px;">{format_html_value(row["mean_baseline"])}</td>'
            )
            table_lines.append(
                f'      <td style="border: 1px solid #999; border-top: {top_border}; padding: 6px;">{format_html_value(row["mean_experiment"])}</td>'
            )
            table_lines.append(
                f'      <td style="border: 1px solid #999; border-top: {top_border}; padding: 6px;">{format_html_value(row["delta_experiment_minus_baseline"])}</td>'
            )
            table_lines.append(
                f'      <td style="border: 1px solid #999; border-top: {top_border}; padding: 6px;">{format_html_value(row["n"])}</td>'
            )
            table_lines.append(
                f'      <td style="border: 1px solid #999; border-top: {top_border}; padding: 6px;">{format_html_value(row["t_stat"])}</td>'
            )
            table_lines.append(
                f'      <td style="border: 1px solid #999; border-top: {top_border}; padding: 6px;">{format_html_value(row["p_value"])}</td>'
            )
            table_lines.append(
                f'      <td style="border: 1px solid #999; border-top: {top_border}; padding: 6px;">{format_html_value(row["cohen_d"])}</td>'
            )
            table_lines.append(
                f'      <td style="border: 1px solid #999; border-top: {top_border}; padding: 6px;">{html.escape(str(row["significance_label"]))}</td>'
            )
            table_lines.append("    </tr>")

    table_lines.extend(["  </tbody>", "</table>"])
    return "\n".join(table_lines)


def resolve_root_dir(input_path):
    if os.path.isabs(input_path):
        return input_path
    if os.path.isdir(input_path):
        return os.path.abspath(input_path)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    candidate = os.path.join(project_root, input_path)
    return os.path.abspath(candidate)


def prepare_numeric_metrics(all_df, exp_col):
    metric_cols = [column for column in all_df.columns if column not in [exp_col, "seed"]]
    numeric_metric_cols = []
    for column in metric_cols:
        cleaned = (
            all_df[column]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.replace("%", "", regex=False)
            .str.strip()
        )
        all_df[column] = pd.to_numeric(cleaned, errors="coerce")
        if all_df[column].notna().any():
            numeric_metric_cols.append(column)
    return all_df, numeric_metric_cols


def filter_core_metrics(metric_cols, core_metrics):
    if not core_metrics:
        return metric_cols
    filtered = [metric for metric in metric_cols if metric in core_metrics]
    if not filtered:
        raise ValueError(f"指定的 CORE_METRICS 无有效匹配: {core_metrics}")
    return filtered


def get_significance_label(metric, delta_value, p_value, alpha=0.05):
    if pd.isna(p_value) or p_value >= alpha or pd.isna(delta_value):
        return ""

    if metric in HIGHER_IS_BETTER_METRICS:
        if delta_value > 0:
            return "↑*"
        if delta_value < 0:
            return "↓*"
    elif metric in LOWER_IS_BETTER_METRICS:
        if delta_value < 0:
            return "↑*"
        if delta_value > 0:
            return "↓*"
    else:
        if delta_value > 0:
            return "+*"
        if delta_value < 0:
            return "-*"
    return ""


def build_summary_with_markers(summary, significance, baseline, metric_cols):
    display = pd.DataFrame(index=summary.index)

    significance_lookup = {}
    if not significance.empty:
        for _, row in significance.iterrows():
            significance_lookup[(row["experiment"], row["metric"])] = row

    for metric in metric_cols:
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"
        formatted_values = []
        for experiment in summary.index:
            mean_value = summary.loc[experiment, mean_col]
            std_value = summary.loc[experiment, std_col]
            marker = ""
            if experiment != baseline:
                row = significance_lookup.get((experiment, metric))
                if row is not None:
                    marker = get_significance_label(metric, row["delta_experiment_minus_baseline"], row["p_value"])
            formatted_values.append(f"{mean_value:.4f} ± {std_value:.4f}{marker}")
        display[metric] = formatted_values

    return display


def build_significance_table(all_df, exp_col, metric_cols, baseline):
    """仅统计各实验相对 baseline 的配对 t 检验结果。"""
    experiments = [experiment for experiment in all_df[exp_col].dropna().unique() if experiment != baseline]
    rows = []
    baseline_df = all_df[all_df[exp_col] == baseline].set_index("seed")

    if baseline_df.empty:
        raise ValueError(f"未找到 baseline 实验: {baseline}")

    for experiment in experiments:
        experiment_df = all_df[all_df[exp_col] == experiment].set_index("seed")
        common_seeds = sorted(set(baseline_df.index) & set(experiment_df.index))

        for metric in metric_cols:
            paired_baseline = baseline_df.loc[common_seeds, metric].astype(float)
            paired_experiment = experiment_df.loc[common_seeds, metric].astype(float)
            valid_mask = paired_baseline.notna() & paired_experiment.notna()
            paired_baseline = paired_baseline[valid_mask]
            paired_experiment = paired_experiment[valid_mask]

            sample_size = int(valid_mask.sum())
            if sample_size >= 2:
                stat, p_value = ttest_rel(paired_experiment, paired_baseline, nan_policy="omit")
                diff = paired_experiment - paired_baseline
                diff_std = float(diff.std(ddof=1)) if sample_size > 1 else np.nan
                effect_size = float(diff.mean() / diff_std) if diff_std and not np.isnan(diff_std) else np.nan
            else:
                stat, p_value, effect_size = np.nan, np.nan, np.nan

            rows.append(
                {
                    "baseline": baseline,
                    "experiment": experiment,
                    "metric": metric,
                    "test": "paired_t",
                    "n": sample_size,
                    "mean_baseline": float(baseline_df[metric].mean(skipna=True)),
                    "mean_experiment": float(experiment_df[metric].mean(skipna=True)),
                    "delta_experiment_minus_baseline": float(experiment_df[metric].mean(skipna=True) - baseline_df[metric].mean(skipna=True)),
                    "t_stat": float(stat) if not pd.isna(stat) else np.nan,
                    "p_value": float(p_value) if not pd.isna(p_value) else np.nan,
                    "cohen_d": effect_size,
                    "significant_p<0.05": bool(p_value < 0.05) if not pd.isna(p_value) else False,
                }
            )

    return pd.DataFrame(rows)

def main(root_dir, baseline, core_metrics=None):
    root_dir = resolve_root_dir(root_dir)
    # 查找所有 seed- 子目录
    seed_dirs = sorted([d for d in glob.glob(os.path.join(root_dir, 'seed-*')) if os.path.isdir(d)])
    if not seed_dirs:
        print(f"未找到 seed-* 子目录: {root_dir}")
        return
    dfs = []
    for d in seed_dirs:
        md_path = os.path.join(d, 'best_metrics.md')
        if not os.path.exists(md_path):
            print(f"{md_path} 不存在，跳过")
            continue
        df = read_metrics(md_path)
        df['seed'] = os.path.basename(d)
        dfs.append(df)
    if not dfs:
        print("没有可用的 best_metrics.md")
        return
    all_df = pd.concat(dfs, ignore_index=True)
    exp_col = 'experiment' if 'experiment' in all_df.columns else all_df.columns[0]
    all_df, metric_cols = prepare_numeric_metrics(all_df, exp_col)
    if not metric_cols:
        raise ValueError("未识别到可用数值指标列，请检查 best_metrics.md 表格格式")
    metric_cols = filter_core_metrics(metric_cols, core_metrics)

    summary = (
        all_df.groupby(exp_col, dropna=False)[metric_cols]
        .agg(["mean", "std"])
        .sort_index()
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]

    significance = build_significance_table(all_df, exp_col, metric_cols, baseline)
    summary_display = build_summary_with_markers(summary, significance, baseline, metric_cols)

    out_path = os.path.join(root_dir, 'summary_metrics.md')
    with open(out_path, 'w', encoding='utf-8') as file:
        file.write("# Metrics Summary\n\n")
        file.write(f"- seeds: {', '.join(os.path.basename(path) for path in seed_dirs)}\n")
        file.write(f"- experiments: {all_df[exp_col].nunique()}\n")
        file.write(f"- metrics: {', '.join(metric_cols)}\n")
        file.write(f"- baseline: {baseline}\n\n")
        file.write("## Mean ± Std by Experiment\n\n")
        file.write("说明：`↑*` 表示相对 baseline 显著更优，`↓*` 表示相对 baseline 显著更差。\n\n")
        file.write(dataframe_to_markdown(summary_display, include_index=True, float_digits=6))

        file.write("\n\n## Baseline Significance Test\n\n")
        file.write("说明：仅统计各实验相对 baseline 的显著性，按相同 seed 对齐后做配对 t 检验（`paired_t`）。\n\n")
        if significance.empty:
            file.write("无可用显著性结果（可能只有 baseline 或有效 seed 数不足）。\n")
        else:
            display_table = significance.copy()
            display_table["significance_label"] = display_table.apply(
                lambda row: get_significance_label(row["metric"], row["delta_experiment_minus_baseline"], row["p_value"]),
                axis=1,
            )
            file.write(significance_table_to_html(display_table, metric_cols))

    print(f"统计结果已保存到 {out_path}")

if __name__ == '__main__':
    ROOT_DIR = r"checkpoints/Chikusei/scale_x4/20260401-000604-Chikusei-stage-1-fdim-256"
    BASELINE = "off-enable_um--sr_loss_weight-10--lr-0.0001--maxEpochs-100--num_tokens-100"
    CORE_METRICS = ["mpsnr", "mssim", "mcc", "mrmse", "msam", "mergas"]
    main(ROOT_DIR, BASELINE, CORE_METRICS)
