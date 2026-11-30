import numpy as np
import pytest

from mldp_fl.data import SyntheticImages, load_datasets, partition, targets_of


def test_iid_covers_every_index_once():
    labels = np.repeat([0, 1, 2], 40)
    parts = partition(labels, 4, "iid", seed=1)
    allidx = np.concatenate(parts)
    assert sorted(allidx.tolist()) == list(range(len(labels)))
    assert max(map(len, parts)) - min(map(len, parts)) <= 1


def test_dirichlet_covers_every_index_and_respects_min_size():
    labels = np.random.default_rng(0).integers(0, 3, 600)
    parts = partition(labels, 5, "dirichlet", alpha=0.5, seed=0, min_size=20)
    allidx = np.concatenate(parts)
    assert sorted(allidx.tolist()) == list(range(len(labels)))
    assert min(map(len, parts)) >= 20


def test_dirichlet_small_alpha_is_more_skewed():
    labels = np.random.default_rng(0).integers(0, 3, 3000)

    def skew(alpha):
        parts = partition(labels, 5, "dirichlet", alpha=alpha, seed=3, min_size=1)
        shares = [np.bincount(labels[p], minlength=3) / len(p) for p in parts]
        return float(np.mean([s.max() for s in shares]))

    assert skew(0.1) > skew(100.0)


def test_unknown_scheme_raises():
    with pytest.raises(ValueError):
        partition(np.zeros(10, dtype=int), 2, "round-robin")


def test_synthetic_split_is_stratified():
    train, test = load_datasets(None, 16, 0.25, 0, synthetic=True, synthetic_samples=400)
    assert len(train) + len(test) == 400
    tr, te = np.bincount(targets_of(train)), np.bincount(targets_of(test))
    assert np.allclose(tr / tr.sum(), te / te.sum(), atol=0.05)


def test_synthetic_images_have_expected_shape():
    ds = SyntheticImages(10, image_size=24)
    x, y = ds[0]
    assert x.shape == (3, 24, 24) and isinstance(y, int)
