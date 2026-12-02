"""Properties of the change made for campaign C006 (no GPU): raw activations whose split comes from the embedding
cache itself, when the config names no reduced-input (PCA) file."""

import numpy as np
import pytest

from src.utils.cp_runs import load_input


def _cache(tmp_path):
    rng = np.random.default_rng(0)
    cache = tmp_path / "emb"
    cache.mkdir()
    np.savez(cache / "chunk00000.npz", ids=np.array(["a", "b", "c"]), split=np.array(["train_cls", "val", "test"]), lengths=np.array([3, 2, 4]),
             y=np.array([0, 1, 3]), layers=np.array([8, 24]), emb_L8=rng.normal(size=(9, 6)).astype(np.float16),
             emb_L24=rng.normal(size=(9, 6)).astype(np.float16))
    np.savez(cache / "chunk00001.npz", ids=np.array(["d", "e"]), split=np.array(["train_size", "cal"]), lengths=np.array([5, 2]),
             y=np.array([4, 0]), layers=np.array([8, 24]), emb_L8=rng.normal(size=(7, 6)).astype(np.float16),
             emb_L24=rng.normal(size=(7, 6)).astype(np.float16))
    return cache


def test_raw_activations_take_the_cache_splits_without_a_pca_file(tmp_path):
    cache = _cache(tmp_path)
    params = {"inputs": {"bb": {"full": str(cache), "layers": [8, 24]}}, "full_width": 6}
    splits = load_input(params, {"backbone": "bb", "depth": 1, "input": 6}, "cpu")
    assert {k: v.ids for k, v in splits.items()} == {"train_cls": ["a"], "val": ["b"], "test": ["c"], "train_size": ["d"], "cal": ["e"]}
    assert {k: v.y for k, v in splits.items()} == {"train_cls": [0], "val": [1], "test": [3], "train_size": [4], "cal": [0]}
    z = np.load(cache / "chunk00001.npz")                    # the layer chosen by depth, rows of the right trace
    assert np.array_equal(splits["cal"].emb[0].numpy(), z["emb_L24"][5:7])
    assert [len(e) for e in splits["train_size"].emb] == [5]


def test_reduced_input_without_a_pca_file_is_an_error(tmp_path):
    params = {"inputs": {"bb": {"full": str(_cache(tmp_path)), "layers": [8, 24]}}, "full_width": 6}
    with pytest.raises(ValueError, match="pca"):
        load_input(params, {"backbone": "bb", "depth": 0, "input": 2}, "cpu")
