"""Official GenEval, DPG-Bench and OneIG-EN prompt protocols."""
from __future__ import annotations
import csv
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from typing import Iterable, Mapping

ASSET_ROOT = files("bench_image._legacy").joinpath("assets")
LOCK_PATH = ASSET_ROOT.joinpath("source_locks", "zimage_base_english_official_v1.json")
PROFILES = ("official_report", "training_monitor")

@dataclass(frozen=True)
class OfficialProtocol:
    name: str
    prompts: int
    samples_per_prompt: int
    resolution_policy: str
    primary_metric: str

    @property
    def images(self) -> int:
        return self.prompts * self.samples_per_prompt


OFFICIAL_PROTOCOLS = {
    "geneval": OfficialProtocol("geneval", 553, 4, "fallback_1024", "overall"),
    "dpgbench": OfficialProtocol("dpgbench", 1065, 4, "fallback_1024", "dpg_score"),
    "oneig_en": OfficialProtocol("oneig_en", 1120, 4, "fallback_1024", "oneig_score"),
}

def load_source_lock() -> dict:
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def expected_image_count(benchmarks: Iterable[str] | None = None) -> int:
    names = normalize_benchmarks(benchmarks)
    return sum(OFFICIAL_PROTOCOLS[name].images for name in names)


def normalize_benchmarks(benchmarks: Iterable[str] | None = None) -> tuple[str, ...]:
    names = tuple(benchmarks or OFFICIAL_PROTOCOLS)
    unknown = sorted(set(names) - set(OFFICIAL_PROTOCOLS))
    if unknown:
        raise ValueError(f"Unknown official benchmark(s): {unknown}")
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate official benchmark(s): {names}")
    return names


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _record(
    benchmark: str,
    prompt_index: int,
    sample_index: int,
    prompt: str,
    metadata: dict,
    height: int = 1024,
    width: int = 1024,
) -> dict:
    return {
        "benchmark": benchmark,
        "prompt_index": int(prompt_index),
        "sample_index": int(sample_index),
        "artifact_id": f"{benchmark}:{prompt_index}:{sample_index}",
        "prompt": str(prompt),
        "height": int(height),
        "width": int(width),
        "resolution_policy": OFFICIAL_PROTOCOLS[benchmark].resolution_policy,
        "metadata": metadata,
    }


def _expand(rows: list[tuple[str, dict, int, int]], benchmark: str, samples: int) -> list[dict]:
    records = []
    for index, (prompt, metadata, height, width) in enumerate(rows):
        for sample in range(samples):
            records.append(_record(benchmark, index, sample, prompt, metadata, height, width))
    return records


def _load_simple_jsonl(path: Path, benchmark: str, samples: int, prompt_key: str = "prompt") -> list[dict]:
    rows = [(str(row[prompt_key]), row, 1024, 1024) for row in _jsonl(path)]
    return _expand(rows, benchmark, samples)


def _load_records(name: str, sources: Mapping[str, Path], samples: int) -> list[dict]:
    if name == "geneval":
        return _load_simple_jsonl(sources["geneval"] / "prompts/evaluation_metadata.jsonl", name, samples)
    if name == "dpgbench":
        data = json.loads((sources[name] / "src/eval/dpgbench/eval_prompts/dpgbench_prompts.json").read_text(encoding="utf-8"))
        rows = [(prompt, {"source_id": source_id}, 1024, 1024) for source_id, prompt in data.items()]
        return _expand(rows, name, samples)
    if name == "oneig_en":
        with (sources[name] / "OneIG-Bench.csv").open(encoding="utf-8", newline="") as handle:
            data = list(csv.DictReader(handle))
        style_path = sources[name] / "scripts/style/style.csv"
        with style_path.open(encoding="utf-8", newline="") as handle:
            style_classes = {
                str(row["id"]): str(row["class"]).strip()
                for row in csv.DictReader(handle)
            }
        rows = []
        for row in data:
            metadata = dict(row)
            metadata["style_class"] = style_classes.get(str(row["id"]), "")
            rows.append((str(row["prompt_en"]), metadata, 1024, 1024))
        return _expand(rows, name, samples)
    raise ValueError(f"Unsupported benchmark: {name}")

def build_records(
    source_dirs: Mapping[str, str | Path],
    benchmarks: Iterable[str] | None = None,
    *,
    profile: str = "official_report",
    smoke_max_prompts_per_benchmark: int | None = None,
    fallback_resolution: int = 1024,
) -> list[dict]:
    """Build deterministic image-level records for generation.

    ``training_monitor`` is explicitly non-reportable and reduces every
    benchmark to one image per prompt.  Smoke limiting preserves official
    sample multiplicity so layout/scorer integration is exercised faithfully.
    """
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}, got {profile!r}")
    fallback_resolution = int(fallback_resolution)
    if fallback_resolution <= 0 or fallback_resolution % 16:
        raise ValueError("fallback_resolution must be a positive multiple of 16")
    names = normalize_benchmarks(benchmarks)
    sources = {name: Path(path).resolve() for name, path in source_dirs.items()}
    output = []
    for name in names:
        protocol = OFFICIAL_PROTOCOLS[name]
        samples = protocol.samples_per_prompt if profile == "official_report" else 1
        records = _load_records(name, sources, samples)
        if protocol.resolution_policy.startswith("fallback_"):
            for row in records:
                row["height"] = fallback_resolution
                row["width"] = fallback_resolution
                row["resolution_policy"] = f"fallback_{fallback_resolution}"
        if len(records) != protocol.prompts * samples:
            raise RuntimeError(
                f"{name} expanded to {len(records)} images; expected {protocol.prompts * samples}"
            )
        if smoke_max_prompts_per_benchmark is not None:
            limit = int(smoke_max_prompts_per_benchmark)
            if limit <= 0:
                raise ValueError("smoke_max_prompts_per_benchmark must be positive")
            records = [row for row in records if row["prompt_index"] < limit]
        output.extend(records)
    for global_index, row in enumerate(output):
        row["index"] = global_index
        row["profile"] = profile
        row["reportable"] = profile == "official_report" and smoke_max_prompts_per_benchmark is None
    return output


def output_path_for_record(root: str | Path, record: Mapping) -> Path:
    """Canonical lossless generation path; scorer layouts are derived later."""
    root = Path(root)
    benchmark = str(record["benchmark"])
    prompt_index = int(record["prompt_index"])
    sample_index = int(record["sample_index"])
    return root / benchmark / "raw_images" / f"{prompt_index:06d}_{sample_index:02d}.png"


def write_records(path: str | Path, records: Iterable[Mapping]) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in records:
            line = json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n"
            handle.write(line)
            count += 1
    return {"path": str(path), "records": count}
