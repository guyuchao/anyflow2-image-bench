"""Torchrun topology, failure propagation, and native worker isolation."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from bench_image.config import worker_environment
from bench_image.distributed import _prepare_inputs


def distributed_worker(rank, rendezvous, directory, failure):
    import torch
    import torch.distributed as dist
    from bench_image.distributed import evaluate_distributed

    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=4)
    root = Path(directory)
    try:
        def score(samples, runtime, *, benchmarks, devices, model_name):
            if failure == 'scorer' and rank == 2:
                raise ValueError('native scorer failed')
            for benchmark in benchmarks:
                (root / f'{benchmark}.json').write_text(json.dumps(dict(rank=rank, devices=devices)))

        prepare = Mock(return_value=['geneval', 'oneig_en', 'dpgbench'])
        summary = Mock(return_value={'benchmark_complete': True, 'image_count': 10952})
        if failure == 'prepare':
            prepare.side_effect = ValueError('invalid images')
        if failure == 'summary':
            summary.side_effect = ValueError('missing completed scorer')
        with patch.dict(os.environ, {'LOCAL_RANK': str(rank % 2), 'LOCAL_WORLD_SIZE': '2'}), \
                patch('bench_image.distributed.load_runtime', return_value={}), \
                patch('bench_image.distributed._prepare_inputs', prepare), \
                patch('bench_image.distributed.evaluate', side_effect=score), \
                patch('bench_image.distributed.write_summary', summary):
            try:
                report = evaluate_distributed(root, 'runtime.json', records_path='records.jsonl',
                    model='fixture', generation_config={'num_inference_steps': 4})
            except RuntimeError as error:
                assert failure, str(error)
                (root / f'error_{rank}.txt').write_text(str(error))
            else:
                assert not failure
                assert report['benchmark_complete']
                (root / f'result_{rank}.json').write_text(json.dumps(report))
            if rank != 0 or failure in ('prepare', 'scorer'):
                summary.assert_not_called()
    finally:
        dist.destroy_process_group()


class DistributedTests(unittest.TestCase):
    def test_metadata_preserves_original_and_model_input_prompts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [dict(benchmark='oneig_en', id=index, prompt=f'prompt {index}',
                flux3_upsampler=f'expanded prompt {index}', seeds=[index*4+j for j in range(4)], metadata={}) for index in range(1120)]
            source = root / 'source.json'
            source.write_text(json.dumps(rows))
            with patch('bench_image.distributed.register_images') as register:
                names = _prepare_inputs(root / 'images', source, 'flux3_upsampler', 'fixture', {'num_inference_steps': 4})
            self.assertEqual(names, ['oneig_en'])
            register.assert_called_once()
            manifest = [json.loads(line) for line in (root / 'images/generation_manifest.jsonl').read_text().splitlines()]
            self.assertEqual(len(manifest), 4480)
            self.assertEqual(manifest[0]['prompt'], 'prompt 0')
            self.assertEqual(manifest[0]['model_input_prompt'], 'expanded prompt 0')
            self.assertEqual(manifest[0]['actual_nfe'], 4)
            self.assertTrue(Path(manifest[0]['image_path']).is_absolute())
            previous = (root / 'images/generation_manifest.jsonl').read_text()
            with patch('bench_image.distributed.register_images'):
                with self.assertRaisesRegex(ValueError, 'incompatible resume'):
                    _prepare_inputs(root / 'images', source, 'prompt', 'fixture', {'num_inference_steps': 4})
            self.assertEqual((root / 'images/generation_manifest.jsonl').read_text(), previous)
            rows[0]['seeds'] = [999, 1, 2, 3]
            source.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError, 'another sample selection'):
                _prepare_inputs(root / 'images', source, 'flux3_upsampler', 'fixture', {'num_inference_steps': 4})

    def test_expansion_preserves_explicit_seed_order_and_restores_native_metadata(self):
        from bench_image.protocols import expand_prompt_records, validate_records
        prompts = [dict(benchmark='geneval', id=7, prompt='a bench', seeds=[19, 3, 701, 42],
                        metadata={'tag': 'single_object', 'include': [{'class': 'bench', 'count': 1}]})]
        records = expand_prompt_records(prompts)
        validate_records(records)
        self.assertEqual([row['seed'] for row in records], [19, 3, 701, 42])
        self.assertEqual([row['sample_index'] for row in records], [0, 1, 2, 3])
        self.assertEqual(records[3]['image_path'], 'geneval/raw_images/000007_03.png')
        self.assertEqual(records[0]['metadata']['prompt'], 'a bench')
        self.assertNotIn('prompt', prompts[0]['metadata'])

    def test_workers_do_not_inherit_outer_torchrun_ranks(self):
        runtime = dict(assets={'ONEIG_QWEN_MODEL': '/model'}, python={'GENERATION_PYTHON': '/python'})
        with patch.dict(os.environ, dict(RANK='8', LOCAL_RANK='0', WORLD_SIZE='16', LOCAL_WORLD_SIZE='4',
                                        MASTER_ADDR='outer-master', MASTER_PORT='12345', CUDA_VISIBLE_DEVICES='2,3,4,5',
                                        TORCHELASTIC_RUN_ID='outer-run', TORCHELASTIC_ERROR_FILE='/tmp/outer-error')):
            env = worker_environment(runtime, world_size=4, model_name='fixture')
        for name in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT'):
            self.assertNotIn(name, env)
        self.assertEqual(env['BENCH_SCORER_WORLD_SIZE'], '4')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '2,3,4,5')
        self.assertFalse(any(key.startswith('TORCHELASTIC_') for key in env))

    def test_node_leaders_share_work_and_all_ranks_receive_failures(self):
        import torch.multiprocessing as mp

        for failure in ('', 'scorer', 'prepare', 'summary'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                mp.start_processes(distributed_worker, args=(str(root / 'rendezvous'), directory, failure),
                                   nprocs=4, start_method='fork')
                if failure:
                    messages = [(root / f'error_{rank}.txt').read_text() for rank in range(4)]
                    self.assertEqual(len(set(messages)), 1)
                    self.assertFalse(list(root.glob('result_*.json')))
                else:
                    reports = [json.loads((root / f'result_{rank}.json').read_text()) for rank in range(4)]
                    self.assertTrue(all(report == reports[0] for report in reports))
                    self.assertEqual(json.loads((root / 'geneval.json').read_text())['rank'], 0)
                    self.assertEqual(json.loads((root / 'dpgbench.json').read_text())['rank'], 0)
                    self.assertEqual(json.loads((root / 'oneig_en.json').read_text())['rank'], 2)


if __name__ == '__main__':
    unittest.main()
