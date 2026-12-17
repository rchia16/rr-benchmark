"""Run with python -m unittest discover -s tests -p 'check_*.py'."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
import torch

from calibration import adaptation_predictions
from dataloader.dataset import KEYS, ContextDataset, fold_datasets, load_domain, metadata
from dataloader.splits import mapped_split
from evaluator import initialize_candidate, rank_models
from models import CandidateModel, NEURAL_CANDIDATES
from models.dsp import roddiger_motion_fraction
from preprocess import filter_imu
from reference import estimate
from utils.metrics import scoring_table
from utils.reproducibility import completed, mark_complete, sha256

DATA = Path("data")


def example_data():
    rows = pd.DataFrame({
        "subject": ["S12"] * 4 + ["S13"] * 4,
        "condition": ["M", "M", "R", "R"] * 2,
        "window_index": list(range(4)) * 2,
        "run_index": 0,
        "source_role": ["train", "train", "purge", "validation"] * 2,
        "reference_start": np.arange(8) * 10, "reference_end": np.arange(8) * 10 + 20,
        "corrected_rr": 12.0,
    })
    rng = np.random.default_rng(7)
    return rows, rng.normal(size=(8, 2400, 6)), rng.normal(size=(8, 360))


class BenchmarkTests(unittest.TestCase):
    def test_fold_and_context(self):
        train, validation, test = fold_datasets(example_data(), "S12")
        self.assertEqual([len(train), len(validation), len(test)], [2, 1, 4])
        self.assertEqual({w.subject for w in train.metadata}, {"S13"})
        context = ContextDataset(test)
        self.assertEqual(context[1][-1].tolist(), [False, False, True, True])
        self.assertEqual(context[2][-1].tolist(), [False, False, False, True])

    def test_model_checkpoint_roundtrip(self):
        torch.set_num_threads(2)
        torch.manual_seed(5)
        train, _, _ = fold_datasets(example_data(), "S12")
        context = torch.stack([ContextDataset(train)[i][-2] for i in range(2)])
        mask = torch.stack([ContextDataset(train)[i][-1] for i in range(2)])
        for name in NEURAL_CANDIDATES:
            with self.subTest(name=name), torch.no_grad():
                model = CandidateModel(name)
                initialize_candidate(model, train, torch.device("cpu"))
                output = model(train.x, context, mask)
                self.assertEqual(output.prediction.shape, (2,))
                self.assertEqual(output.latent.shape, (2, 128))
                restored = CandidateModel(name)
                initialize_candidate(restored, train, torch.device("cpu"))
                restored.load_state_dict(model.state_dict(), strict=True)
                torch.testing.assert_close(restored(train.x, context, mask).prediction, output.prediction)

    def test_raw_chest_alignment(self):
        times = np.arange(-1, 362) / 18
        samples = 500 * np.sin(2 * np.pi * 0.25 * times)
        status, wave, rate = estimate(times, samples)
        self.assertEqual(status, "valid")
        self.assertEqual(wave.shape, (360,))
        self.assertAlmostEqual(rate, 15, delta=0.7)
        self.assertEqual(estimate(times[2:], samples[2:])[0], "unbracketed_grid")
        self.assertEqual(estimate(times[:-8], samples[:-8])[0], "unbracketed_grid")
        keep = (times < 5) | (times > 6)
        self.assertEqual(estimate(times[keep], samples[keep])[0], "irregular_or_missing_samples")

    def test_motion_threshold(self):
        raw = np.zeros((100, 6))
        raw[:3, :3] = -11
        self.assertEqual(roddiger_motion_fraction(raw, 256), 0.03)
        raw[2, :3] = 10
        self.assertLess(roddiger_motion_fraction(raw, 256), 0.03)

    def test_prefix_labels_only(self):
        target = dict(prediction=np.zeros(5), latent=np.zeros((5, 2)), target=np.array([5, 7, 9, 99, 80]))
        y, _, _ = adaptation_predictions("prefix_median", {}, {}, target, [0, 1, 2], [3, 4])
        np.testing.assert_equal(y, [7, 7])

    def test_participant_weighting(self):
        rows = pd.DataFrame(dict(domain="mr", model="imu_rr", condition="M", rr_true=0,
                                 subject=["S12", "S12", "S12", "S13"],
                                 seed=[0, 0, 1, 0], rr_pred=[1., 1., 3., 8.]))
        _, summary = scoring_table(rows)
        self.assertTrue(summary.MAE_mean.eq(5).all())

    def test_ranking_uses_fold_metrics(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            tasks = [("imu_rr", 0, "S12"), ("imu_rr", 1, "S12")]
            for model, seed, subject in tasks:
                folder = run / "mr/folds" / model / f"seed_{seed:03}" / subject
                folder.mkdir(parents=True)
                row = dict(model=model, seed=seed, subject=subject, MAE=1.00000004 + seed,
                           RMSE=2.1, Pearson_r=0.4, bias=0.1)
                pd.DataFrame([row]).to_csv(folder / "metrics.csv", index=False)
            rank_models(run, tasks)
            leaderboard = pd.read_csv(run / "mr/leaderboard.csv")
            self.assertAlmostEqual(leaderboard.MAE.item(), 1.50000004, places=12)

    def test_resume_rejects_corruption(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertFalse(completed(folder))
            (folder / "metrics.csv").write_text("MAE\n1\n")
            mark_complete(folder, ["metrics.csv"])
            self.assertTrue(completed(folder))
            (folder / "metrics.csv").write_text("changed")
            with self.assertRaises(ValueError):
                completed(folder)


@unittest.skipUnless((DATA / "manifest.json").is_file(), "extract the Zenodo archive for data checks")
class DatasetTests(unittest.TestCase):
    def test_artifacts(self):
        for name, expected in json.loads((DATA / "manifest.json").read_text())["sha256"].items():
            self.assertEqual(sha256(DATA / name), expected, name)

    def test_reconstruct_inputs(self):
        for domain, expected in (("mr", 817), ("stroop", 1429)):
            windows, imu, pressure = load_domain(DATA, domain)
            self.assertEqual(len(windows), expected)
            raw = DATA / "raw" / domain
            x = np.load(raw / "imu.npy", mmap_mode="r")
            with np.load(raw / "pressure.npz") as archive:
                t, v, offsets = archive["time"], archive["values"], archive["offsets"]
            for row in windows.itertuples():
                i = row.raw_index
                a, b = offsets[i:i + 2]
                status, wave, rate = estimate(t[a:b], v[a:b])
                self.assertEqual(status, "valid")
                np.testing.assert_allclose(rate, row.corrected_rr, atol=1e-5, rtol=0)
                np.testing.assert_allclose(wave, pressure[row.Index], atol=1e-6)
                np.testing.assert_allclose(filter_imu(x[i]), imu[row.Index], atol=1e-8)

    def test_chronology(self):
        valid = load_domain(DATA, "stroop")[0]
        original = pd.read_csv(DATA / "processed/stroop/calibration_partitions.csv")
        for setting, expected in (("chronological_12_valid", (15, 1207)), ("fixed_chronological", (9, 705))):
            participants = count = 0
            for subject, rows in original.groupby("subject"):
                current = metadata(valid[valid.subject == subject])
                prefix, purge, scored, error = mapped_split(
                    metadata(rows), rows.set_index(KEYS[1:]).partition, current, setting, 120, 10, 1
                )
                if error:
                    continue
                self.assertEqual(len(prefix), 12)
                if setting == "chronological_12_valid":
                    self.assertEqual(len(purge), 1)
                    self.assertGreater(min(current[i].start_time for i in scored), current[purge[0]].end_time)
                participants += 1
                count += len(scored)
            self.assertEqual((participants, count), expected)
