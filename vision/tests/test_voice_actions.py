"""Local voice normalization only. No credentials, recording or API calls."""

import unittest

from range_server import RangeRequestHandler


class VoiceActionTest(unittest.TestCase):
    def setUp(self):
        self.handler = object.__new__(RangeRequestHandler)

    def test_related_contact_does_not_change_role_or_grade(self):
        cases = [
            ("Скидкой забил", "attack", "kill"),
            ("Атака, на страховке подняли", "attack", "covered"),
            ("Поднял на страховке", "cover", "in_play"),
            ("Свободный мяч принял идеально", "freeball", "perfect"),
            ("Перекинул свободный мяч через сетку", "free_return", "in_play"),
            ("Переходящая передача", "set", "overpass"),
            ("Приём подачи, переходящий", "reception", "overpass"),
            ("В защите поднял под атаку", "defense", "positive"),
            ("В защите поднял, сразу за сетку", "defense", "overpass"),
            ("Свободный мяч", None, None),
        ]
        for phrase, action, result in cases:
            with self.subTest(phrase=phrase):
                event = dict(action=action, result=result, rallyOutcome=None)
                self.assertEqual(self.handler.normalize_voice_event(phrase, event.copy()), event)

    def test_negated_dig_is_still_a_loss(self):
        event = dict(action="defense", result="in_play")
        self.assertEqual(
            self.handler.normalize_voice_event("В защите не поднял", event),
            dict(action="defense", result="error", rallyOutcome="lost"),
        )
