from __future__ import annotations

import numpy as np

from src.data.noise import inject_symmetric_label_noise
from src.data.probes import ProbeBatch, UnlabeledProbeDataset, select_probe_indices
from src.data.splits import canonical_split


def test_canonical_splits_are_disjoint_and_stable() -> None:
    left = canonical_split(10_000, 123, probe_pool_size=100, val_sanity_size=200)
    right = canonical_split(10_000, 123, probe_pool_size=100, val_sanity_size=200)
    assert left.digest == right.digest
    assert set(left.train_fit).isdisjoint(left.probe_pool)
    assert set(left.train_fit).isdisjoint(left.val_sanity)
    assert set(left.probe_pool).isdisjoint(left.val_sanity)
    assert len(left.train_fit) + len(left.probe_pool) + len(left.val_sanity) == 10_000


def test_label_noise_is_seeded_and_always_changes_selected_labels() -> None:
    labels = np.arange(1_000) % 10
    left = inject_symmetric_label_noise(labels, 0.2, 10, 91)
    right = inject_symmetric_label_noise(labels, 0.2, 10, 91)
    assert np.array_equal(left.noisy_labels, right.noisy_labels)
    assert left.changed_mask.sum() == 200
    assert np.all(left.noisy_labels[left.changed_mask] != labels[left.changed_mask])
    assert np.all(left.noisy_labels[~left.changed_mask] == labels[~left.changed_mask])


def test_probe_objects_are_structurally_unlabeled() -> None:
    probe = ProbeBatch(inputs=np.ones((4, 2)))
    dataset = UnlabeledProbeDataset(["x0", "x1"])
    assert probe.labels is None
    assert list(dataset) == ["x0", "x1"]
    assert not hasattr(dataset, "labels")
    assert not hasattr(dataset, "targets")


def test_documented_canonical_split_hashes() -> None:
    expected = {
        60_000: "4f02701d49602d24b8ff92d95ed0807406aeacfbdec6dd31e2fc954daa7cf748",
        50_000: "7b8c763764d91bd5694754ece06816a534a72fb796ef0bf4f6678a25a9aa90c1",
        464_809: "db7802845859eb022f85e16043cead331b20616af60878927938925165ff979d",
    }
    for pool_size, digest in expected.items():
        assert canonical_split(pool_size, 20_260_716).digest == digest


def test_canonical_probe_is_seeded_and_drawn_only_from_probe_pool() -> None:
    split = canonical_split(1_000, 7, probe_pool_size=100, val_sanity_size=100)
    left = select_probe_indices(split.probe_pool, size=50, seed=8)
    right = select_probe_indices(split.probe_pool, size=50, seed=8)
    assert np.array_equal(left, right)
    assert len(np.unique(left)) == 50
    assert set(left).issubset(set(split.probe_pool))
