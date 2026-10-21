"""Reversible fraction credit that survives releases until the cable falls."""


class CableFractionCredit:
    version = 'held_intervals_release_debits_v1'

    def __init__(self, fraction):
        self.previous_fraction = float(fraction)
        self.paid_intervals = []

    def update(self, fraction, holding):
        """Pay held rises and refund only paid intervals crossed by any fall.

        Inputs are already clipped to the configured fraction cap. Unheld
        motion advances the baseline without earning credit. Unlike an episode
        high-water reward, a refunded interval can earn credit again, preserving
        ordinary positive lift progress without allowing net reward from cycles.
        """
        fraction = float(fraction)
        credit = 0.
        if holding and fraction > self.previous_fraction:
            credit = fraction - self.previous_fraction
            if self.paid_intervals and self.paid_intervals[-1][1] == self.previous_fraction:
                self.paid_intervals[-1][1] = fraction
            else:
                self.paid_intervals.append([self.previous_fraction, fraction])

        retained = []
        for lower, upper in self.paid_intervals:
            remaining_upper = min(upper, max(lower, fraction))
            credit -= upper - remaining_upper
            if remaining_upper > lower:
                retained.append([lower, remaining_upper])
        self.paid_intervals = retained
        self.previous_fraction = fraction
        return float(credit)
