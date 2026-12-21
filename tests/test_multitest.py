import numpy as np

from fansent.multitest import benjamini_hochberg, correct, holm, n_untestable


def test_bh_hand_computed():
    p = [0.01, 0.04, 0.03, 0.005]
    np.testing.assert_allclose(benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])


def test_holm_hand_computed():
    p = [0.01, 0.04, 0.03, 0.005]
    np.testing.assert_allclose(holm(p), [0.03, 0.06, 0.06, 0.02])


def test_caps_at_one_and_empty():
    assert holm([0.9, 0.8]).max() == 1.0
    assert benjamini_hochberg([0.9, 0.8]).max() <= 1.0
    assert holm([]).size == 0 and benjamini_hochberg([]).size == 0


def test_holm_never_below_bh():
    p = np.random.default_rng(0).uniform(size=30) ** 2
    assert (holm(p) >= benjamini_hochberg(p) - 1e-12).all()


def test_untestable_row_scored_as_p_one_family_keeps_size():
    p = [0.001, 0.02, np.nan, 0.3]
    q, h, untestable = correct(p)
    np.testing.assert_allclose(q, [0.004, 0.04, 1.0, 0.4])
    np.testing.assert_allclose(h, [0.004, 0.06, 1.0, 0.6])
    assert untestable == 1
    np.testing.assert_allclose(benjamini_hochberg([np.nan, np.nan]), [1.0, 1.0])
    assert n_untestable([0.1, np.inf, np.nan]) == 2
