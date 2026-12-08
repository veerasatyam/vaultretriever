import numpy as np

from vault.he import polarize as pol


def test_polys_fix_endpoints():
    for name in ("f3", "f5", "f3f3", "f7"):
        assert abs(pol.plain(name, 0.0)) < 1e-12 and abs(pol.plain(name, 1.0) - 1) < 1e-12


def test_bound_dominates_actual_error():
    for name in ("f3", "f5", "f3f3", "f7"):
        for d in (1e-3, 1e-2, 2e-2):
            actual = max(abs(pol.plain(name, d)), abs(1 - pol.plain(name, 1 - d)))
            assert actual <= pol.POLYS[name]["bound"](d) * (1 + 1e-9)


def test_goldenretriever_bound_miss():
    """GoldenRetriever's f7 at delta=0.02 gives ~5.6e-6, above its own 0.5/60000 = 8.3e-6? No: above 8.33e-7."""
    err = pol.plain("f7", 0.02)
    assert err > 0.5 / 60000 / 10  # 8.33e-7 target (with their 1/10 margin) is missed
    assert 5e-6 < err < 6e-6


def test_budget_and_choice():
    nb = pol.rows_per_bucket(1000, 32)
    assert abs(nb - 93.75) < 1e-9
    assert abs(pol.budget(nb) - 1 / (510 * nb)) < 1e-15
    assert pol.POLYS["f5"]["bound"](0.02) > pol.budget(nb)  # f5 is too weak at this load
    assert pol.choose(0.02, nb) in ("f7", "f3f3")  # a degree >= 7 polarizer is needed
    assert pol.choose(1e-4, nb) == "f3"
