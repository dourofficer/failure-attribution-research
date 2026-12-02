"""The gradient-norm ratio windows and the weight rule."""

from src.experiments.c004_set_size_loss_revision.cp_grad_ratio_new_losses.ratios import ratios, weights


def test_ratio_windows_and_zero_gradient():
    steps = [{"step": s, "epoch": s // 2, "grad_cls": 2.0, "grad_size_a": 1.0 + (s // 2), "size_a": 0.5, "grad_size_b": 0.0, "size_b": 0.0} for s in range(8)]
    r = ratios(steps, best_epoch=3, names=["a", "b"])
    assert r["a"]["init"] == 2.0 and r["a"]["epoch1"] == 1.0 and r["a"]["selected"] == 0.5
    assert r["b"] == {"init": None, "epoch1": None, "selected": None, "loss_init": 0.0, "loss_epoch1": 0.0, "loss_selected": 0.0}
    assert r["a"]["loss_epoch1"] == 0.5


def test_weights_are_three_fractions_of_the_ratio():
    assert weights(2.04) == [0.2, 0.61, 2.0]
    assert weights(None) is None
