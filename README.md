# AnyFlow2 Image Bench

Generate images first, then score them with three native image benchmarks:
**GenEval, DPG-Bench, and OneIG-EN**. The package provides a Python API, a CLI,
and an interface for FAR evaluation inside an existing `torchrun` allocation.

## Protocols

| Benchmark | Prompts | Images per prompt | Images | Headline metric |
| --- | ---: | ---: | ---: | --- |
| `geneval` | 553 | 4 | 2,212 | GenEval |
| `dpgbench` | 1,065 | 4 | 4,260 | DPG-Bench |
| `oneig_en` | 1,120 | 4 | 4,480 | OneIG-EN Overall |
| **Total** | **2,738** | | **10,952** | **3 columns** |

Default images are 1024 × 1024. For prompt index `p` and repetition `s`, the
seed is `base + 1000*p + s`, with base 0. Compact FAR metadata can instead
supply explicit ordered seeds; the adapter preserves them. Original prompt
IDs and complete four-image repetition groups are required for full reports.

GenEval reports its six task categories and their mean. DPG-Bench uses the
native dependency-aware mPLUG questions and four-image grids. OneIG keeps all
five native components: alignment, text, reasoning, style, and diversity,
including its official style encoders and DreamSim. GenEval and OneIG headline
fractions are multiplied by 100; DPG retains its native score scale.

## Install

```bash
git clone https://github.com/guyuchao/anyflow2-image-bench.git
cd anyflow2-image-bench
python -m pip install .
export BENCH_IMAGE_CACHE=/path/to/persistent/bench-image
bench-image setup --dry-run
bench-image setup
bench-image doctor --gpu
```

Setup creates separate generation, GenEval, DPG, and OneIG environments. The
controller does not import their incompatible numerical dependencies. Run
installation, CUDA builds, and scoring on allocated compute nodes. The bundled
installation recipes target Linux x86_64 and require Conda and a matching
CUDA compiler for GenEval's MMCV build. On other platforms, supply a runtime
using existing compatible environments and weights.

Pinned source/model revisions are in `src/bench_image/data/resources.json`;
environment recipes are in `src/bench_image/data/environments.json`. Accept
upstream gated-model terms and authenticate outside the repository when needed.
The original mPLUG ModelScope endpoint and OneIG CSD Google Drive file are
mutable upstream distributions; preserve download receipts and cached weights
for repeat studies.

A runtime JSON contains `cache_root`, `source_root`, `setup_python`, `python`,
`assets`, and optional `environment`. `python` selects the generation and three
worker interpreters. `assets` selects the scorer checkpoints. `${CACHE}` paths
expand relative to `cache_root`. `bench-image setup` writes `runtime.json` under
`BENCH_IMAGE_CACHE`; the Python API reads that default without extra arguments.
Use `--runtime` or `ImageBench(runtime=...)` for another explicit configuration.

## Generate and score

Use one directory per model, with generated PNGs directly under each benchmark:

```text
my_model/
├── geneval/000000_00.png ...
├── dpgbench/000000_00.png ...
└── oneig_en/000000_00.png ...
```

Pass `my_model` as the input directory. Older results with a `raw_images/` subdirectory must move their PNGs up one level.

```python
from pathlib import Path
from bench_image import ImageBench
from bench_image.protocols import output_path_for_record, write_jsonl

bench = ImageBench(devices="0,1,2,3", resolution=1024, seed=0)
records = bench.generation_samples()
root = Path("runs/my_model")
write_jsonl(root / "records.jsonl", records)
for record in records:
    image = native_generate(record)  # Your model's generator.
    target = output_path_for_record(root, record)
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG")

report = bench.evaluate(root, model="my_model", records=records)
print(report["headline_metrics"])
```

Generation and scoring run separately so generation weights need not remain
resident during evaluation. Save the actual model revision and inference
settings. The evaluator scores original benchmark text even if generation uses
an expanded prompt. For FLUX.3 comparisons, reuse one frozen prompt-upsample
cache across models. Native FLUX export generation and prompt upsampling are
also available through `bench-image generate` and `bench-image pup`; see their
`--help` output. Unknown custom pipeline classes are rejected.

```bash
bench-image samples --output runs/my_model/records.jsonl
# Generate the selected images with your own pipeline, then:
bench-image evaluate --run runs/my_model --devices 0,1,2,3 --model-name my_model
bench-image collect --run runs/my_model
```

`evaluate --benchmarks geneval` selects one of the three scorers. One-, four-,
and eight-GPU scorer allocations are supported. A prompt-ID subset is explicitly
a diagnostic fixture; it cannot be reported as a full-benchmark result. Missing
images, incomplete repetition groups, failed judgments, and nonfinite scores
are errors. Failed scores are not replaced with zeros. Compatible completed
scorers are reused on retry; existing evidence is not overwritten.

Outputs include `records.jsonl`, generation metadata, raw scorer responses,
per-benchmark `complete.json` and `summary.json`, final `summary.json`, and
`metrics_summary.csv`. The final summary contains exactly the three headline
columns for a full run; OneIG component scores remain in its detailed results.

## FAR / torchrun

Install this package with its `distributed` extra, or use an environment that
already contains PyTorch:

```bash
python -m pip install '.[distributed]'
```

After generation, every rank in the initialized process group calls:

```python
from bench_image import ImageBench

report = ImageBench().evaluate_distributed(
    samples_dir,
    records_path=benchmark_metadata_json,
    model=model_name,
    caption_key="prompt",  # Use flux3_upsampler for cached FLUX.3 inputs.
    generation_config={"num_inference_steps": 4, "height": 1024, "width": 1024},
)
```

Each node leader scores its assigned benchmarks with that node's GPUs. All
ranks receive preparation/scoring failures and the final report. Worker
subprocesses do not inherit the outer `torchrun` rank variables. FAR's compact
metadata must contain `benchmark`, benchmark-local `id`, original `prompt`,
ordered `seeds`, scoring `metadata`, and the selected model-input caption field.

## Fixed-image diagnostic example

`examples/reference.zip` contains **56 original images**: 24 GenEval, 8 DPG,
and 24 OneIG images. Their original prompt IDs and repetition groups are kept.
Lossless WebP storage restores identical RGB PNG pixels. The archive contains
only these three benchmarks, their selection, generation settings, and measured
historical reference scores.

```bash
bench-image example --archive examples/reference.zip --output runs/reference
bench-image evaluate --run runs/reference --devices 0 --model-name reference
bench-image collect --run runs/reference
bench-image verify --expected runs/reference/expected_metrics.json --actual runs/reference/summary.json
```

The example is a diagnostic subset, not a model-quality benchmark result.
Reference values were measured on the supplied images; GPU kernels and scorer
environments can affect numerical/judge results. `verify` retains the explicit
per-metric tolerance and reports differences rather than changing expectations.

## Development

```bash
python -m unittest discover -s tests -v
python -m compileall -q src scripts
git diff --check
```

## License and attribution

The integration code is Apache-2.0. See `LICENSE` and `NOTICE`. Official benchmark
code, prompts, model weights, and generated-image terms retain their upstream
licenses. This package downloads official assets separately and includes no
scorer weights. See the packaged source lock for upstream attribution.
