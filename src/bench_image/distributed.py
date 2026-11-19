"""Run native scorers inside an existing torchrun allocation."""

from datetime import timedelta
import json
import os
from pathlib import Path

from .api import register_images
from .config import load_runtime
from .generation import _lock
from .protocols import BENCHMARKS, expand_prompt_records, read_jsonl, validate_records, write_jsonl
from .scoring import evaluate, write_summary


def _on_rank_zero(action, group):
    import torch.distributed as dist

    result = [None]
    if dist.get_rank() == 0:
        try:
            result[0] = {'value': action()}
        except Exception as error:
            result[0] = {'error': f'{type(error).__name__}: {error}'}
    dist.broadcast_object_list(result, src=0, group=group)
    if 'error' in result[0]:
        raise RuntimeError(result[0]['error'])
    return result[0]['value']


def _prepare_inputs(root, records_path, caption_key, model, generation_config):
    records = expand_prompt_records(json.loads(Path(records_path).read_text()),
        height=generation_config.get('height',1024),width=generation_config.get('width',1024))
    validate_records(records, require_full=True)
    root.mkdir(parents=True, exist_ok=True)
    record_path = root / 'records.jsonl'
    if record_path.exists() and read_jsonl(record_path) != records:
        raise ValueError('Output contains another sample selection')
    _lock(root / 'generation_config.json', dict(generation_config, model=model, caption_key=caption_key))
    manifest = [dict(row, image_path=str(root / row['image_path']),
                     model_input_prompt=row[caption_key],
                     actual_nfe=generation_config['num_inference_steps']) for row in records]
    write_jsonl(root / 'records.jsonl', records)
    write_jsonl(root / 'generation_manifest.jsonl', manifest)
    register_images(records, root, root)
    return [name for name in BENCHMARKS if any(row['benchmark'] == name for row in records)]


def evaluate_distributed(samples_dir, runtime, *, records_path, model, caption_key='prompt', generation_config):
    """One process per node scores its assigned benchmarks using that node's GPUs.

    All ranks participate in CPU collectives for preparation, failure propagation,
    and final collection. Native scorer environments stay isolated from torchrun.
    """
    import torch.distributed as dist

    if not dist.is_initialized():
        raise RuntimeError('Initialize a distributed process group before image evaluation.')
    rank, world_size = dist.get_rank(), dist.get_world_size()
    local_world_size = int(os.environ['LOCAL_WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])
    if local_world_size <= 0 or world_size % local_world_size:
        raise ValueError('Distributed image evaluation requires the same GPU count on each node.')
    node_rank, nodes = rank // local_world_size, world_size // local_world_size
    root = Path(samples_dir).resolve()
    group = dist.new_group(backend='gloo', timeout=timedelta(hours=4))
    try:
        runtime = _on_rank_zero(lambda: load_runtime(runtime), group)
        benchmarks = _on_rank_zero(
            lambda: _prepare_inputs(root, records_path, caption_key, model, generation_config), group)
        error = None
        if local_rank == 0:
            try:
                for benchmark in benchmarks[node_rank::nodes]:
                    evaluate(root, runtime, benchmarks=[benchmark],
                             devices=','.join(str(index) for index in range(local_world_size)), model_name=model)
            except Exception as failure:
                error = f'rank {rank}: {type(failure).__name__}: {failure}'
        failures = [None] * world_size
        dist.all_gather_object(failures, error, group=group)
        if any(failures):
            raise RuntimeError('Image scoring failed: ' + '; '.join(value for value in failures if value))
        return _on_rank_zero(lambda: write_summary(root), group)
    finally:
        dist.destroy_process_group(group)
