#!/usr/bin/env python3

import hashlib
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# ========================== 全局配置（按需修改） ==========================
PROJECT_ROOT = os.environ.get("SMGSR_PROJECT_ROOT", "/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR")
PYTHON_BIN = os.environ.get("SMGSR_PYTHON_BIN", "/new_home/zhaobinhan/miniconda3/envs/SMG_HSI_SR/bin/python")
SCREEN_LOG_DIR = os.environ.get("SMGSR_SCREEN_LOG_DIR", "/new_home/zhaobinhan/SMGuideSR/SMG_HSI_SR/screen_logs")

# 方式1：直接在这里写目录列表（可相对 PROJECT_ROOT）
FOLDERS = [
    "config/Houston/scale_x4/20260417-Houston-stage-2-head-only",
    "config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/seed-2026",
    "config/Pavia/scale_x4/20260417-Pavia-stage-2-head-only/seed-3407",
]

# 方式2：从文件读取目录列表（每行一个目录，支持 # 注释）；不用就设为 None
FOLDERS_FILE = os.environ.get("SMGSR_FOLDERS_FILE")
# 方式3：从文件读取 YAML/目录路径列表（每行一个路径，支持 # 注释）
# 可混合写 YAML 文件和目录；目录会递归展开为其中的 YAML。
INPUTS_FILE = os.environ.get("SMGSR_INPUTS_FILE")

TASK_MEMORY_MB = int(os.environ.get("SMGSR_TASK_MEMORY_MB", "18000"))
GPU_CAPACITY_MB = int(os.environ.get("SMGSR_GPU_CAPACITY_MB", str(20 * 1024)))
POLL_SECONDS = int(os.environ.get("SMGSR_POLL_SECONDS", "60"))
DRY_RUN = os.environ.get("SMGSR_DRY_RUN", "false").lower() in {"1", "true", "yes"}
DRY_RUN_GPU_SLOTS = os.environ.get("SMGSR_DRY_RUN_GPU_SLOTS", "1,1")
MAX_BATCH_SIZE = int(os.environ.get("SMGSR_MAX_BATCH_SIZE", "2")) if os.environ.get("SMGSR_MAX_BATCH_SIZE") else 2
POST_BATCH_GRACE_SECONDS = int(os.environ.get("SMGSR_POST_BATCH_GRACE_SECONDS", "60"))
AUTO_CONFIRM = os.environ.get("SMGSR_AUTO_CONFIRM", "true").lower() in {"1", "true", "yes"}
# ======================================================================


def read_folders_from_file(file_path: Path) -> List[str]:
    items: List[str] = []
    with file_path.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            items.append(line)
    return items


def resolve_folder_paths(project_root: Path, folders: List[str]) -> List[Path]:
    resolved: List[Path] = []
    for item in folders:
        folder = Path(item)
        if not folder.is_absolute():
            folder = project_root / folder
        resolved.append(folder)
    return resolved


def resolve_input_paths(project_root: Path, items: List[str]) -> List[Path]:
    resolved: List[Path] = []
    for item in items:
        path = Path(item)
        if not path.is_absolute():
            path = project_root / path
        resolved.append(path)
    return resolved


def get_gpu_memory_used_mb() -> List[int]:
    commands = [
        [
            "nvidia-smi",
            "--query-gpu=memory.used",
            "--format=csv,noheader,nounits",
        ],
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
    ]
    last_stderr = ""

    for command in commands:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0:
            last_stderr = result.stderr.strip()
            continue

        values: List[int] = []
        for line in result.stdout.strip().splitlines():
            text = line.strip()
            if not text:
                continue
            if "," in text:
                parts = [part.strip() for part in text.split(",")]
                if len(parts) >= 4:
                    values.append(int(parts[3]))
            else:
                values.append(int(text))
        if values:
            return values

    raise RuntimeError(
        "执行 nvidia-smi 失败，请确认 NVIDIA 驱动可用。\n"
        f"stderr: {last_stderr}"
    )


def wait_until_two_gpus_idle(threshold_mb: int, poll_seconds: int) -> None:
    while True:
        memory_used = get_gpu_memory_used_mb()
        if len(memory_used) < 2:
            raise RuntimeError(
                f"检测到 GPU 数量为 {len(memory_used)}，少于 2 张，无法按双卡条件调度。"
            )

        gpu0, gpu1 = memory_used[0], memory_used[1]
        ok = gpu0 < threshold_mb and gpu1 < threshold_mb
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"[{timestamp}] GPU0={gpu0}MB, GPU1={gpu1}MB, "
            f"阈值<{threshold_mb}MB, 状态={'满足' if ok else '等待'}"
        )
        if ok:
            return
        time.sleep(poll_seconds)


def sanitize_session_name(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "-", name)
    safe = re.sub(r"-+", "-", safe).strip("-.")
    if not safe:
        safe = "session"
    return safe


def build_session_name(folder_name: str, yaml_stem: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = sanitize_session_name(f"{timestamp}-{folder_name}-{yaml_stem}")
    short_hash = hashlib.md5(base.encode("utf-8")).hexdigest()[:6]
    max_len = 64
    if len(base) > max_len - 7:
        base = base[: max_len - 7]
    return f"{base}-{short_hash}"


def screen_session_exists(session_name: str) -> bool:
    result = subprocess.run(["screen", "-ls"], capture_output=True, text=True, check=False)
    output = f"{result.stdout}\n{result.stderr}"
    pattern = re.compile(rf"\.{re.escape(session_name)}\s")
    return bool(pattern.search(output))

def launch_yaml_in_screen(
    session_name: str,
    project_root: Path,
    yaml_file: Path,
    dry_run: bool,
) -> None:
    try:
        yaml_arg = yaml_file.relative_to(project_root).as_posix()
    except ValueError:
        yaml_arg = str(yaml_file)

    log_dir = Path(SCREEN_LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{session_name}.log"
    tag_value = yaml_file.stem
    run_command = " && ".join(
        [
            f"cd {shlex.quote(str(project_root))}",
            (
                f"SMGSR_TAG={shlex.quote(tag_value)} "
                f"exec {shlex.quote(PYTHON_BIN)} main.py -a {shlex.quote(yaml_arg)}"
            ),
        ]
    )

    if dry_run:
        print(f"[DRY-RUN] 创建会话: {session_name}")
        print(f"[DRY-RUN]   {run_command}")
        return

    subprocess.run(
        ["screen", "-L", "-Logfile", str(log_file), "-dmS", session_name, "bash", "-lc", run_command],
        check=True,
    )


def list_yaml_files(folder: Path) -> List[Path]:
    items = sorted(folder.glob("*.yaml")) + sorted(folder.glob("*.yml"))
    unique_items: List[Path] = []
    seen = set()
    for item in items:
        key = item.resolve()
        if key in seen:
            continue
        seen.add(key)
        unique_items.append(item)
    return unique_items


def list_yaml_files_recursive(path: Path) -> List[Path]:
    if path.is_file():
        if path.suffix.lower() in {".yaml", ".yml"}:
            return [path]
        return []

    items = sorted(path.rglob("*.yaml")) + sorted(path.rglob("*.yml"))
    unique_items: List[Path] = []
    seen = set()
    for item in items:
        key = item.resolve()
        if key in seen:
            continue
        seen.add(key)
        unique_items.append(item)
    return unique_items


def collect_yaml_files_from_inputs(project_root: Path, input_paths: List[Path]) -> List[Path]:
    all_yaml_files: List[Path] = []
    for path in input_paths:
        yaml_files = list_yaml_files_recursive(path)
        if not yaml_files:
            print(f"[WARN] 路径下无 YAML 文件，跳过: {path}")
            continue

        try:
            display_path = path.relative_to(project_root)
        except ValueError:
            display_path = path

        print(f"[INFO] 从路径收集到 YAML: {display_path} -> {len(yaml_files)} 个")
        all_yaml_files.extend(yaml_files)

    dedup_yaml_files: List[Path] = []
    seen_yaml = set()
    for item in all_yaml_files:
        key = item.resolve()
        if key in seen_yaml:
            continue
        seen_yaml.add(key)
        dedup_yaml_files.append(item)
    return dedup_yaml_files


def confirm_yaml_plan(project_root: Path, yaml_files: List[Path]) -> bool:
    print("\n本次预计运行 YAML 清单：")
    for index, yaml_file in enumerate(yaml_files, start=1):
        try:
            display_path = yaml_file.relative_to(project_root).as_posix()
        except ValueError:
            display_path = str(yaml_file)
        print(f"  [{index:03d}] {display_path}")

    if AUTO_CONFIRM:
        print("\n[AUTO_CONFIRM] 自动确认继续执行。")
        return True

    while True:
        answer = input("\n请确认是否继续执行？输入 y 继续，其它键取消 [y/N]: ").strip().lower()
        if answer in {"y", "yes"}:
            return True
        if answer in {"", "n", "no"}:
            return False
        print("输入无效，请输入 y 或 n。")


def estimate_gpu_slots(memory_used: List[int], task_memory_mb: int, gpu_capacity_mb: int) -> Dict[str, int]:
    if len(memory_used) < 2:
        raise RuntimeError(
            f"检测到 GPU 数量为 {len(memory_used)}，少于 2 张，无法按双卡条件调度。"
        )
    if task_memory_mb <= 0:
        raise ValueError("task_memory_mb 必须大于 0")
    if gpu_capacity_mb <= 0:
        raise ValueError("gpu_capacity_mb 必须大于 0")

    slots: Dict[str, int] = {}
    for gpu_index in (0, 1):
        used = max(0, memory_used[gpu_index])
        remaining = max(0, gpu_capacity_mb - used)
        slots[f"cuda:{gpu_index}"] = remaining // task_memory_mb
    return slots


def get_dry_run_slots() -> Dict[str, int]:
    parts = [part.strip() for part in DRY_RUN_GPU_SLOTS.split(",")]
    if len(parts) != 2:
        raise ValueError("SMGSR_DRY_RUN_GPU_SLOTS 格式必须是 'gpu0_slots,gpu1_slots'")
    gpu0_slots = int(parts[0])
    gpu1_slots = int(parts[1])
    return {
        "cuda:0": max(0, gpu0_slots),
        "cuda:1": max(0, gpu1_slots),
    }


def wait_for_available_slots(
    task_memory_mb: int,
    gpu_capacity_mb: int,
    poll_seconds: int,
) -> Tuple[List[int], Dict[str, int]]:
    if DRY_RUN:
        slots = get_dry_run_slots()
        print(
            "[DRY-RUN] 跳过 nvidia-smi，使用模拟槽位: "
            f"cuda:0={slots['cuda:0']}, cuda:1={slots['cuda:1']}"
        )
        return [0, 0], slots

    while True:
        memory_used = get_gpu_memory_used_mb()
        slots = estimate_gpu_slots(memory_used, task_memory_mb, gpu_capacity_mb)
        total_slots = sum(slots.values())
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        print(
            f"[{timestamp}] GPU0={memory_used[0]}MB(可再放 {slots['cuda:0']} 个), "
            f"GPU1={memory_used[1]}MB(可再放 {slots['cuda:1']} 个), "
            f"单任务预算={task_memory_mb}MB, 单卡上限={gpu_capacity_mb}MB, "
            f"本轮可启动总数={total_slots}"
        )
        if total_slots > 0:
            return memory_used, slots
        time.sleep(poll_seconds)


def plan_batch_assignments(
    yaml_files: List[Path],
    available_slots: Dict[str, int],
    max_batch_size: Optional[int],
) -> Dict[str, object]:
    remaining_slots = dict(available_slots)
    total_slots = sum(remaining_slots.values())
    if max_batch_size is not None:
        if max_batch_size <= 0:
            raise ValueError("MAX_BATCH_SIZE 必须大于 0 或设为 None")
        total_slots = min(total_slots, max_batch_size)

    selected = yaml_files[:total_slots]
    assignments: Dict[Path, str] = {}
    assigned_counts = {"cuda:0": 0, "cuda:1": 0}

    for yaml_file in selected:
        target_device = max(
            remaining_slots,
            key=lambda device: (remaining_slots[device], -assigned_counts[device], device),
        )
        if remaining_slots[target_device] <= 0:
            break
        assignments[yaml_file] = target_device
        remaining_slots[target_device] -= 1
        assigned_counts[target_device] += 1

    return {
        "selected": list(assignments.keys()),
        "assignments": assignments,
        "counts": assigned_counts,
        "unused_slots": remaining_slots,
    }


def read_training_device(yaml_file: Path) -> Optional[str]:
    inline_pattern = re.compile(
        r"^(\s*Training\s+device\s*:\s*)([\"']?)(cuda:[01])\2(\s*(?:#.*)?)$"
    )
    section_pattern = re.compile(r"^(\s*)Training\s*:\s*(?:#.*)?$")
    device_pattern = re.compile(r"^(\s*)device\s*:\s*([\"']?)(cuda:[01])\2(\s*(?:#.*)?)$")

    in_training = False
    training_indent = 0

    with yaml_file.open("r", encoding="utf-8") as file:
        for raw_line in file:
            line = raw_line.rstrip("\n")

            inline_match = inline_pattern.match(line)
            if inline_match:
                return inline_match.group(3)

            section_match = section_pattern.match(line)
            if section_match:
                in_training = True
                training_indent = len(section_match.group(1))
                continue

            stripped = line.strip()
            current_indent = len(line) - len(line.lstrip(" "))

            if in_training:
                if stripped and current_indent <= training_indent:
                    in_training = False
                else:
                    device_match = device_pattern.match(line)
                    if device_match and len(device_match.group(1)) > training_indent:
                        return device_match.group(3)
    return None


def rewrite_training_device(yaml_file: Path, target_device: str) -> bool:
    inline_pattern = re.compile(
        r"^(\s*Training\s+device\s*:\s*)([\"']?)(cuda:[01])\2(\s*(?:#.*)?)$"
    )
    section_pattern = re.compile(r"^(\s*)Training\s*:\s*(?:#.*)?$")
    device_pattern = re.compile(r"^(\s*)device\s*:\s*([\"']?)(cuda:[01])\2(\s*(?:#.*)?)$")

    lines = yaml_file.read_text(encoding="utf-8").splitlines(keepends=True)

    in_training = False
    training_indent = 0

    for index, raw_line in enumerate(lines):
        line = raw_line[:-1] if raw_line.endswith("\n") else raw_line

        inline_match = inline_pattern.match(line)
        if inline_match:
            quote = inline_match.group(2)
            current = inline_match.group(3)
            if current == target_device:
                return False

            suffix = inline_match.group(4)
            new_line = f"{inline_match.group(1)}{quote}{target_device}{quote}{suffix}"
            lines[index] = f"{new_line}\n" if raw_line.endswith("\n") else new_line
            yaml_file.write_text("".join(lines), encoding="utf-8")
            return True

        section_match = section_pattern.match(line)
        if section_match:
            in_training = True
            training_indent = len(section_match.group(1))
            continue

        stripped = line.strip()
        current_indent = len(line) - len(line.lstrip(" "))

        if in_training:
            if stripped and current_indent <= training_indent:
                in_training = False
                continue

            device_match = device_pattern.match(line)
            if device_match and len(device_match.group(1)) > training_indent:
                current = device_match.group(3)
                if current == target_device:
                    return False

                quote = device_match.group(2)
                suffix = device_match.group(4)
                prefix = f"{device_match.group(1)}device: "
                new_line = f"{prefix}{quote}{target_device}{quote}{suffix}"
                lines[index] = f"{new_line}\n" if raw_line.endswith("\n") else new_line
                yaml_file.write_text("".join(lines), encoding="utf-8")
                return True

    return False


def rebalance_batch_training_devices(assignments: Dict[Path, str], dry_run: bool) -> Dict[str, int]:
    changed_count = 0
    target_counts = {"cuda:0": 0, "cuda:1": 0}

    for yaml_file, target_device in assignments.items():
        target_counts[target_device] += 1
        if not dry_run and rewrite_training_device(yaml_file, target_device):
            changed_count += 1

    return {
        "changed": changed_count,
        "cuda0": target_counts["cuda:0"],
        "cuda1": target_counts["cuda:1"],
    }


def main() -> int:
    project_root = Path(PROJECT_ROOT).resolve()

    if not project_root.exists():
        print(f"[ERROR] project root 不存在: {project_root}", file=sys.stderr)
        return 1

    input_paths_raw: List[str] = []

    if INPUTS_FILE:
        inputs_file = Path(INPUTS_FILE)
        if not inputs_file.is_absolute():
            inputs_file = project_root / inputs_file
        if not inputs_file.exists():
            print(f"[ERROR] --inputs-file 不存在: {inputs_file}", file=sys.stderr)
            return 1
        input_paths_raw.extend(read_folders_from_file(inputs_file))
    else:
        input_paths_raw.extend(FOLDERS_FILE and [] or list(FOLDERS))
        if FOLDERS_FILE:
            folder_file = Path(FOLDERS_FILE)
            if not folder_file.is_absolute():
                folder_file = project_root / folder_file
            if not folder_file.exists():
                print(f"[ERROR] --folders-file 不存在: {folder_file}", file=sys.stderr)
                return 1
            input_paths_raw.extend(read_folders_from_file(folder_file))

    if not input_paths_raw:
        print(
            "[ERROR] 未提供任何输入。请配置 FOLDERS / FOLDERS_FILE，或传入 INPUTS_FILE。",
            file=sys.stderr,
        )
        return 1

    input_paths = resolve_input_paths(project_root, input_paths_raw)

    for path in input_paths:
        if not path.exists():
            print(f"[ERROR] 路径不存在: {path}", file=sys.stderr)
            return 1

    all_yaml_files = collect_yaml_files_from_inputs(project_root, input_paths)

    if not all_yaml_files:
        print("[ERROR] 所有目录均未找到 YAML 文件。", file=sys.stderr)
        return 1

    print(f"\n总计发现 YAML: {len(all_yaml_files)} 个。")
    if not confirm_yaml_plan(project_root, all_yaml_files):
        print("[INFO] 用户取消执行。")
        return 0

    print(
        "将按动态显存容量分批执行：只根据“单任务预算显存”和“单卡容量上限”决定本轮可启动任务数。"
    )
    print(
        f"规则：单任务预算={TASK_MEMORY_MB}MB，单卡容量上限={GPU_CAPACITY_MB}MB，"
        f"轮询间隔={POLL_SECONDS}s，批后保护等待={POST_BATCH_GRACE_SECONDS}s。"
    )

    pending_yaml_files = list(all_yaml_files)
    batch_index = 0

    while pending_yaml_files:
        batch_index += 1
        print("\n" + "=" * 80)
        print(f"[批次 {batch_index}] 剩余待处理 YAML 数量: {len(pending_yaml_files)}")
        print("等待出现可用显存槽位...")
        memory_used, available_slots = wait_for_available_slots(
            task_memory_mb=TASK_MEMORY_MB,
            gpu_capacity_mb=GPU_CAPACITY_MB,
            poll_seconds=POLL_SECONDS,
        )

        plan = plan_batch_assignments(
            yaml_files=pending_yaml_files,
            available_slots=available_slots,
            max_batch_size=MAX_BATCH_SIZE,
        )
        batch_yaml_files = plan["selected"]
        assignments = plan["assignments"]
        assigned_counts = plan["counts"]

        if not batch_yaml_files:
            print("[WARN] 当前虽检测到可用槽位，但本轮未选出任务，等待下一轮。")
            time.sleep(POLL_SECONDS)
            continue

        print(
            f"本轮显存快照: GPU0={memory_used[0]}MB, GPU1={memory_used[1]}MB；"
            f"计划启动 {len(batch_yaml_files)} 个任务。"
        )

        rebalance_result = rebalance_batch_training_devices(assignments, dry_run=DRY_RUN)
        print(
            "批内 Training device 分配完成: "
            f"cuda:0={rebalance_result['cuda0']}, "
            f"cuda:1={rebalance_result['cuda1']}, "
            f"改写文件={rebalance_result['changed']}"
        )

        launched = 0
        for yaml_file in batch_yaml_files:
            folder_name = yaml_file.parent.name
            yaml_stem = yaml_file.stem
            session_name = build_session_name(folder_name, yaml_stem)

            if screen_session_exists(session_name):
                print(f"[WARN] 会话已存在，跳过: {session_name}")
                continue

            launch_yaml_in_screen(
                session_name=session_name,
                project_root=project_root,
                yaml_file=yaml_file,
                dry_run=DRY_RUN,
            )
            launched += 1
            device = assignments.get(yaml_file) or read_training_device(yaml_file) or "unknown"
            print(f"[OK] 已提交: {session_name} -> {yaml_file.name} ({device})")
            time.sleep(1.1)

        pending_yaml_files = pending_yaml_files[len(batch_yaml_files):]

        print(
            f"批次完成: {batch_index}，本轮新提交 {launched} 个任务；"
            f"计划分配 cuda:0={assigned_counts['cuda:0']}，cuda:1={assigned_counts['cuda:1']}。"
        )

        if pending_yaml_files:
            print(
                f"等待 {POST_BATCH_GRACE_SECONDS} 秒后再评估下一批，避免任务尚未爬升到显存峰值时被误判。"
            )
            time.sleep(POST_BATCH_GRACE_SECONDS)

    print("\n全部目录处理结束。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
