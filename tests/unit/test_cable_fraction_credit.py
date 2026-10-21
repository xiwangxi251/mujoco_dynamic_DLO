import pytest

from panda_cable_grasp.rl.cable_fraction_credit import CableFractionCredit


def test_spawn_and_external_lift_cannot_create_credit_or_debt():
    credit = CableFractionCredit(.20)
    assert credit.update(.20, True) == 0.
    assert credit.update(0., False) == 0.
    assert credit.update(.30, False) == 0.
    assert credit.update(.30, True) == 0.
    assert credit.update(0., True) == 0.


def test_disjoint_paid_intervals_follow_their_fraction_levels():
    credit = CableFractionCredit(0.)
    assert credit.update(.10, True) == pytest.approx(.10)
    assert credit.update(.20, False) == 0.
    assert credit.update(.30, True) == pytest.approx(.10)
    assert credit.update(.25, False) == pytest.approx(-.05)
    assert credit.update(.15, False) == pytest.approx(-.05)
    assert credit.update(.10, False) == 0.  # The external .10-.20 interval was never paid.
    assert credit.update(0., False) == pytest.approx(-.10)
    assert credit.update(0., False) == 0.


def test_release_before_or_after_fall_has_identical_net_reward():
    totals = []
    for release_before in [False, True]:
        credit = CableFractionCredit(0.)
        total = 0.
        for _ in range(100):
            total += credit.update(.30, True)
            total += credit.update(.30, not release_before)
            total += credit.update(.05, not release_before)
            total += credit.update(0., False)
        totals.append(total)
    assert totals == pytest.approx([0., 0.])


def test_partial_drop_and_held_recovery_preserve_outstanding_credit():
    credit = CableFractionCredit(0.)
    rewards = [credit.update(.30, True), credit.update(.10, False),
               credit.update(.20, True), credit.update(.20, False)]
    assert rewards == pytest.approx([.30, -.20, .10, 0.])
    assert sum(rewards) == pytest.approx(.20)
    assert credit.update(0., False) == pytest.approx(-.20)
