"""Causal repetition counting on nonoverlapping decisions, not force scoring."""
import math


class RepCounter:
    def __init__(self, target='tongue_palate_press', release='rest', min_press_s=.3, min_release_s=.3,
                 max_press_s=10., enter_confidence=.8, stay_confidence=.6):
        if not isinstance(target, str) or not target or not isinstance(release, str) or not release or target == release:
            raise ValueError('distinct target and confirmed release class required')
        if any(not math.isfinite(x) or x <= 0 for x in (min_press_s, min_release_s, max_press_s)) or max_press_s < min_press_s:
            raise ValueError('invalid duration rules')
        if not 0 <= stay_confidence <= enter_confidence <= 1:
            raise ValueError('confidence rules must satisfy 0 <= stay <= enter <= 1')
        self.target, self.release = target, release
        self.min_press, self.min_release, self.max_press = min_press_s, min_release_s, max_press_s
        self.enter, self.stay = enter_confidence, stay_confidence
        self.previous_end = None
        self.count = 0
        self._reset()

    def _reset(self):
        self.armed = False
        self.press_start = None
        self.press_end = None
        self.rest_start = None

    def update(self, start_s, end_s, label, confidence, valid=True):
        if not all(math.isfinite(t) for t in (start_s, end_s)) or start_s < 0 or end_s <= start_s:
            raise ValueError('invalid decision interval')
        if self.previous_end is not None and start_s < self.previous_end - 1e-9:
            raise ValueError('decisions must be nonoverlapping and ordered')
        if type(valid) is not bool:
            raise ValueError('valid must be boolean')
        if valid and (not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError('valid decision requires finite confidence in [0,1]')
        gap = self.previous_end is not None and start_s > self.previous_end + 1e-9
        self.previous_end = end_s
        if gap or not valid:
            self._reset()
            return None
        if label == self.release and confidence >= self.enter:
            if self.rest_start is None: self.rest_start = start_s
            if end_s - self.rest_start >= self.min_release - 1e-9:
                event = None
                if self.press_start is not None and self.min_press - 1e-9 <= self.press_end - self.press_start <= self.max_press:
                    self.count += 1
                    event = dict(repetition=self.count, start_s=self.press_start, end_s=self.press_end,
                                 confirmed_at_s=end_s, press_quality='not_assessed')
                self.press_start = self.press_end = None
                self.armed = True
                return event
        elif label == self.target and confidence >= (self.stay if self.press_start is not None else self.enter):
            # A brief release followed by another press is ambiguous, never two reps.
            if self.press_start is not None and self.rest_start is not None:
                self._reset()
                return None
            if self.armed:
                self.rest_start = None
                if self.press_start is None: self.press_start = start_s
                self.press_end = end_s
                if end_s - self.press_start > self.max_press: self._reset()
        else:
            self._reset()
        return None


def count_repetitions(rows, **rules):
    counter = RepCounter(**rules)
    events = []
    for row in rows:
        event = counter.update(row['start_s'], row['end_s'], row['class_label'], row.get('probability'), row['valid'])
        if event: events.append(event)
    return dict(repetitions=events, count=counter.count, rules=rules,
                scope='temporal software logic; correctness and movement labels require independent validation',
                unfinished_press=counter.press_start is not None)
