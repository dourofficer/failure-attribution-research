"""Properties of the gradient-ratio summary and the selection table (no GPU)."""

from src.experiments.c003_conformal_training_reduced_scorer.cp_ce_select.evaluate import selection_grid, selection_markdown
from src.experiments.c003_conformal_training_reduced_scorer.cp_ce_select.grad_ratio import ratios


def _steps():
    rows = []
    for step in range(0, 200, 25):                       # 50 steps per epoch, 4 epochs
        epoch = step // 50
        rows.append({"step": step, "epoch": epoch, "grad_cls": 2.0 * (epoch + 1), "grad_size_tau0.1": 1.0, "grad_size_tau0.05": 4.0})
    return rows


def test_ratios_are_read_at_the_first_step_the_second_epoch_and_the_selected_epoch():
    r = ratios(_steps(), best_epoch=3, taus=[0.05, 0.1])
    assert r["0.1"] == {"init": 2.0, "epoch1": 4.0, "selected": 8.0}
    assert r["0.05"] == {"init": 0.5, "epoch1": 1.0, "selected": 2.0}


def test_ratios_fall_back_to_the_nearest_logged_epoch():
    steps = [s for s in _steps() if s["epoch"] != 1]     # an epoch shorter than the logging interval
    assert ratios(steps, best_epoch=1, taus=[0.1])["0.1"] == {"init": 2.0, "epoch1": 2.0, "selected": 2.0}


def test_selection_grid_keeps_the_best_run_of_each_depth_and_input():
    table = [
        {"hp": {"depth": 0, "input": 64, "width": 64}, "size_rel": 0.5},
        {"hp": {"depth": 0, "input": 64, "width": 128}, "size_rel": 0.4},
        {"hp": {"depth": 3, "input": 4096, "width": 64}, "size_rel": 0.3},
    ]
    grid = selection_grid(table)
    assert grid == {"0/64": 0.4, "3/4096": 0.3}
    md = selection_markdown(grid, [9, 18, 27, 36])
    assert "| 0 (9) | 0.400 |  |" in md and "| 3 (36) |  | 0.300 |" in md
