"""Unchanged, previously validated DPG aggregation adapters."""
import json, math, re
from pathlib import Path

def finite(value: object, label: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise RuntimeError(f"Non-finite metric {label}: {value}")
    return number

def collect_dpg(run_root: Path, expected_images: int) -> dict:
    output = run_root / "scoring" / "dpgbench"
    text = (output / "results.txt").read_text(encoding="utf-8")
    matches = re.findall(r"DPG-Bench score:\s*([-+0-9.eE]+)", text)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one DPG score, found {matches}")
    detail = output / "results_detail.txt"
    if not detail.is_file():
        raise FileNotFoundError(detail)
    image_paths = {
        line.split(", ", 1)[0]
        for line in detail.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    expected_grids = expected_images // 4
    if len(image_paths) != expected_grids:
        raise RuntimeError(f"DPG scored grids mismatch: {len(image_paths)} != {expected_grids}")
    return {"score": finite(matches[0], "dpgbench.score"), "grid_count": len(image_paths)}
