from tools.analysis.report_rule_v2 import count_close_attempts


def test_close_attempts_follow_hysteresis_instead_of_descent_count():
    assert count_close_attempts([0., 1., -.8, -.2, -.9, 0., .4, -.9]) == 2
    assert count_close_attempts([0., 1., .2]) == 0
