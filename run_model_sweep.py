from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


SUPPORTED_KEYS = {
    "dataset_dir",
    "prompts_csv",
    "clips_meta",
    "output_dir",
    "prompt_mode",
    "model_mode",
    "model_name",
    "seed",
    "width",
    "height",
    "clip_ids",
    "num_inference_steps",
    "guidance_scale",
    "negative_prompt",
    "variant",
    "local_files_only",
    "no_safetensors",
    "disable_safety_checker",
    "clip_fps",
    "skip_clip_animation",
}

BOOL_FLAGS = {
    "local_files_only",
    "no_safetensors",
    "disable_safety_checker",
    "skip_clip_animation",
}


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    unknown = sorted(set(config) - SUPPORTED_KEYS)
    if unknown:
        raise ValueError(f"{path} has unsupported keys: {unknown}")
    return config


def command_from_config(config: dict[str, Any], overrides: argparse.Namespace) -> list[str]:
    merged = dict(config)
    if overrides.clip_ids:
        merged["clip_ids"] = overrides.clip_ids
    if overrides.width:
        merged["width"] = overrides.width
    if overrides.height:
        merged["height"] = overrides.height
    if overrides.num_inference_steps is not None:
        merged["num_inference_steps"] = overrides.num_inference_steps

    command = [sys.executable, "run_generation.py"]
    for key in sorted(merged):
        value = merged[key]
        if value is None:
            continue
        flag = f"--{key}"
        if key in BOOL_FLAGS:
            if value:
                command.append(flag)
            continue
        command.extend([flag, str(value)])
    return command


def run_sequential(commands: list[list[str]]) -> int:
    for command in commands:
        print(f"[RUN] {' '.join(command)}", flush=True)
        completed = subprocess.run(command)
        if completed.returncode != 0:
            return completed.returncode
    return 0


def run_parallel(commands: list[list[str]]) -> int:
    processes: list[subprocess.Popen[bytes]] = []
    for command in commands:
        print(f"[RUN] {' '.join(command)}", flush=True)
        processes.append(subprocess.Popen(command))

    return_code = 0
    for process in processes:
        code = process.wait()
        if code != 0 and return_code == 0:
            return_code = code
    return return_code


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multiple run_generation.py configs sequentially or in parallel."
    )
    parser.add_argument("configs", type=Path, nargs="+", help="JSON config files to run.")
    parser.add_argument("--parallel", action="store_true", help="Run all configs at once.")
    parser.add_argument("--clip_ids", type=str, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commands = [command_from_config(load_config(path), args) for path in args.configs]
    code = run_parallel(commands) if args.parallel else run_sequential(commands)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
