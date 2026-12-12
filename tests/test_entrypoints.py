"""Tests for CLI defaults, dataset selection, and path resolution."""
import contextlib
import io
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from experiments.cli import build_parser, parse_args


ROOT = Path(__file__).resolve().parents[1]

# Expected dataset defaults and incremental task definitions.
EXPECTED = {
    'Augsburg': (300, 3, 0.75, 0.0005, 2, True,
                 [[1, 2, 3, 4], [5, 6], [7]]),
    'Berlin': (300, 3, 0.75, 0.0001, 2, True,
               [[1, 2, 3, 4], [5, 6], [7, 8]]),
    'Houston2013': (300, 13, 0.8, 0.0005, 2, True,
                    [list(range(1, 9)), list(range(9, 13)), [13, 14, 15]]),
    'Houston2018': (300, 11, 0.8, 0.0005, 2, True,
                    [list(range(1, 12)), [12, 13, 14], [15, 16, 17], [18, 19, 20]]),
    'MUUFL': (300, 11, 0.8, 0.0005, 2, True,
              [list(range(1, 8)), [8, 9], [10, 11]]),
    'Trento': (200, 11, 0.8, 0.0005, 5, True,
               [[1, 2, 3], [4, 5], [6]]),
    'Dizhi6': (300, 3, 0.75, 0.0001, 2, False,
               [[1, 2, 3, 4], [5], [6]]),
    'Dizhi7': (300, 3, 0.75, 0.0001, 2, False,
               [[1, 2, 3, 4], [5, 6], [7]]),
}


def output_files():
    """Track all result paths so even an empty new run directory is detected."""
    entries = set()
    for name in ('results', 'results_dizhi', 'checkpoints'):
        path = ROOT / name
        if path.exists():
            entries.add(str(path.relative_to(ROOT)))
            entries.update(str(p.relative_to(ROOT)) for p in path.rglob('*'))
    return entries


class EntryPointTests(unittest.TestCase):
    def test_original_dataset_defaults_and_task_definitions(self):
        for dataset, expected in EXPECTED.items():
            with self.subTest(dataset=dataset):
                args, _ = parse_args(['--dataset', dataset])
                epoch, patch, masking, pretrain_lr, memory, pretrain, tasks = expected
                self.assertEqual(args.dataset, dataset)
                self.assertEqual(args.epoch, epoch)
                self.assertEqual(args.patch_size, patch)
                self.assertAlmostEqual(args.masking_ratio, masking)
                self.assertAlmostEqual(args.pretrain_lr, pretrain_lr)
                self.assertEqual(args.memory_size_per_class, memory)
                self.assertEqual(args.do_pretrain, pretrain)
                self.assertEqual(args.task_definitions,
                                 {i + 1: labels for i, labels in enumerate(tasks)})
                self.assertEqual(args.num_tasks, len(tasks))
                self.assertEqual(args.model, 'CLIP_Pro')
                self.assertEqual(args.seed, 2)
                self.assertEqual(args.training_sample, 100)
                self.assertEqual(args.pretrain_epochs, 100)
                self.assertAlmostEqual(args.lr, 0.0005)
                self.assertAlmostEqual(args.lr_prompt, 0.0005)
                self.assertEqual((args.vit_dim, args.vit_depth, args.vit_heads,
                                  args.vit_mlp_dim, args.embedding_dim),
                                 (128, 4, 8, 128, 512))

    def test_hunan_alias_selects_six_classes(self):
        args, _ = parse_args(['--dataset', 'Hunan'])
        self.assertEqual(args.dataset, 'Dizhi6')
        self.assertEqual(args.nclasses, 6)
        self.assertEqual(args.task_definitions, {1: [1, 2, 3, 4], 2: [5], 3: [6]})
        self.assertEqual(Path(args.gt), ROOT / 'Datasets' / 'Dizhi6' / 'GT.tif')

    def test_cli_overrides_apply_after_dataset_defaults(self):
        args, _ = parse_args(['--dataset', 'Houston2013', '--patch_size', '7',
                              '--epoch', '2', '--lr', '0.002', '--seed', '17',
                              '--tasks', '1,2,3,4,5;6,7,8,9,10;11,12,13,14,15'])
        self.assertEqual(args.patch_size, 7)
        self.assertEqual(args.epoch, 2)
        self.assertAlmostEqual(args.lr, 0.002)
        self.assertEqual(args.seed, 17)
        self.assertEqual(args.task_definitions,
                         {1: [1, 2, 3, 4, 5], 2: [6, 7, 8, 9, 10],
                          3: [11, 12, 13, 14, 15]})

    def test_explicit_false_disables_pretraining(self):
        args, _ = parse_args(['--dataset', 'Trento', '--do_pretrain', 'False'])
        self.assertFalse(args.do_pretrain)

    def test_task_count_is_derived_from_complete_override(self):
        args, _ = parse_args(['--dataset', 'Dizhi6', '--tasks', '1,2,3;4,5,6'])
        self.assertEqual(args.num_tasks, 2)
        self.assertEqual(args.task_definitions, {1: [1, 2, 3], 2: [4, 5, 6]})

    def test_unknown_dataset_and_invalid_tasks_fail_before_training(self):
        invalid = [
            ['--dataset', 'does-not-exist'],
            ['--dataset', 'Dizhi6', '--tasks', '1,2,3;4,5'],  # missing class
            ['--dataset', 'Dizhi6', '--tasks', '1,2,3;4,5,6,6'],  # duplicate
            ['--dataset', 'Dizhi6', '--tasks', '0,1,2,3;4,5,6'],  # background
            ['--dataset', 'Dizhi6', '--tasks', '1,2,3;4,5,7'],  # out of range
            ['--dataset', 'Dizhi6', '--tasks', '1,2,3;;4,5,6'],  # empty stage
        ]
        for argv in invalid:
            with self.subTest(argv=argv), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    parse_args(argv)
                self.assertEqual(error.exception.code, 2)

    def test_default_data_weights_and_output_paths_are_inside_copy(self):
        for dataset in EXPECTED:
            args, _ = parse_args(['--dataset', dataset])
            fields = ['folder', 'local_clip_path', 'pretrained_encoder_fold', 'output']
            if dataset.startswith('Dizhi'):
                fields.extend(['hsi', 'sar', 'gt'])
            for field in fields:
                with self.subTest(dataset=dataset, field=field):
                    value = Path(getattr(args, field))
                    self.assertTrue(value.is_absolute(), str(value))
                    value.relative_to(ROOT)  # requires paths to stay inside the project root

    def test_direct_parser_remains_available_without_torch(self):
        for dataset in ('Dizhi6', 'Dizhi7'):
            args = build_parser(dataset).parse_args([])
            self.assertEqual(args.dataset, dataset)
            self.assertFalse(args.do_pretrain)

    def test_dry_run_from_another_directory_needs_only_standard_library(self):
        before = output_files()
        with tempfile.TemporaryDirectory() as cwd:
            for dataset in EXPECTED:
                with self.subTest(dataset=dataset):
                    completed = subprocess.run(
                        [sys.executable, '-S', '-B', str(ROOT / 'main.py'),
                         '--dataset', dataset, '--dry-run'],
                        cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                        text=True, timeout=30,
                    )
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    self.assertIn(dataset, completed.stdout)
            self.assertEqual(list(Path(cwd).iterdir()), [])
        self.assertEqual(output_files(), before)


if __name__ == '__main__':
    unittest.main()
