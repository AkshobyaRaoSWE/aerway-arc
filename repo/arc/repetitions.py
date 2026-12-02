"""Causal repetition counting on nonoverlapping decisions, not force scoring."""
import math


def _finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


class RepCounter:
    def __init__(self, target='tongue_palate_press', release='rest', min_press_s=.3, min_release_s=.3,
                 max_press_s=10., enter_confidence=.8, stay_confidence=.6):
        if not isinstance(target, str) or not target.strip() or not isinstance(release, str) or not release.strip() or target == release:
            raise ValueError('distinct target and confirmed release class required')
        if any(not _finite_number(x) or x <= 0 for x in (min_press_s, min_release_s, max_press_s)) or max_press_s < min_press_s:
            raise ValueError('invalid duration rules')
        if (not all(_finite_number(x) for x in (stay_confidence, enter_confidence))
                or not 0 <= stay_confidence <= enter_confidence <= 1):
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
        if not all(_finite_number(t) for t in (start_s, end_s)) or start_s < 0 or end_s <= start_s:
            raise ValueError('invalid decision interval')
        if self.previous_end is not None and start_s < self.previous_end - 1e-9:
            raise ValueError('decisions must be nonoverlapping and ordered')
        if not isinstance(label, str) or not label.strip():
            raise ValueError('decision class must be a nonempty string')
        if type(valid) is not bool:
            raise ValueError('valid must be boolean')
        if valid and (not _finite_number(confidence) or not 0 <= confidence <= 1):
            raise ValueError('valid decision requires finite confidence in [0,1]')
        gap = self.previous_end is not None and start_s > self.previous_end + 1e-9
        self.previous_end = end_s
        if gap or not valid:
            self._reset()
        if not valid:
            return None
        if label == self.release and confidence >= self.enter:
            if self.rest_start is None: self.rest_start = start_s
            if end_s - self.rest_start >= self.min_release - 1e-9:
                event = None
                if self.press_start is not None and self.min_press - 1e-9 <= self.press_end - self.press_start <= self.max_press + 1e-9:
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
                if end_s - self.press_start > self.max_press + 1e-9: self._reset()
        else:
            self._reset()
        return None


def count_repetitions(rows, **rules):
    counter = RepCounter(**rules)
    events = []
    identity = None
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('decisions must contain row objects')
        current = tuple(row.get(key) for key in ('participant_id', 'session_id'))
        for key, value in zip(('participant_id', 'session_id'), current):
            if key in row and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f'{key} must be a nonempty string when supplied')
        if identity is None:
            identity = current
        elif current != identity:
            raise ValueError('participant/session identity must stay constant within a repetition stream')
        causal = {'decision_start_s', 'decision_end_s', 'available_at_s'}
        if causal.intersection(row):
            if not causal.issubset(row):
                raise ValueError('causal decisions require start, end and availability together')
            start, end, available = (row[key] for key in ('decision_start_s', 'decision_end_s', 'available_at_s'))
            if (not all(_finite_number(x) for x in (start, end, available))
                    or available < 0 or available > start + 1e-9):
                raise ValueError('decision interval precedes prediction availability')
        else:
            start, end = row['start_s'], row['end_s']
        event = counter.update(start, end, row['class_label'], row.get('probability'), row['valid'])
        if event: events.append(event)
    return dict(repetitions=events, count=counter.count, rules=rules,
                scope='temporal software logic; correctness and movement labels require independent validation',
                unfinished_press=counter.press_start is not None)
