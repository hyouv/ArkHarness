"""Offline checks for replacement operators, short names and dim facing outlines."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from harness.core.checkpoint import GameState
from harness.screen.deploy import facing_outline_center
from harness.screen.read import CATALOG, Reader, short_operator


class ReplacementCards(TestCase):
    def setUp(self):
        self.reader = Reader(CATALOG, {"shop": {"classifierROI": [0, 0, 40, 40], "rewardOffsetY": 0}})
        self.state = GameState()
        self.reader.bind_stand_ins(self.state.stand_ins)

    def reward(self, name, level, *bonds):
        frame = Mock(shop_evidence={})
        frame.text.return_value = level
        frame.rows.return_value = [SimpleNamespace(text=b, score=.99) for b in bonds]
        position = dict(engineIndex=0, center=[600, 600], priceROI=[514, 520, 26, 24],
                        nameROI=[480, 671, 115, 27], tierROI=[459, 529, 20, 23])
        with patch("harness.screen.read.card_identity", return_value=(None, name, None)):
            return self.reader.read_shop_slot(frame, position, reward_phase=True)

    def test_alias_is_limited_to_one_match_and_can_be_restored(self):
        card = self.reward("Pith", "IV", "萨尔贡", "奥术")
        self.assertEqual((card["id"], card["price"]), ("chess_char_4_24_a", 0))
        saved = self.state.stand_ins.copy()
        self.assertEqual(saved, {card["id"]: "Pith"})
        self.reader.bind_stand_ins(GameState().stand_ins)
        self.assertNotIn("Pith", self.reader.shop_names)
        self.assertFalse(self.reader.stand_in_names)
        self.reader.bind_stand_ins(saved)
        self.assertEqual(self.reader.stand_in_names["chess_char_4_24_b"], "Pith")
        self.assertEqual(len(self.reader.shop_names["Pith"]), 2)

    def test_ambiguous_or_missing_labels_do_not_guess(self):
        self.assertIsNone(self.reward("Pith", "IV", "奥术"))
        self.assertIsNone(self.reward("Pith", "IV"))
        self.assertIsNone(self.reward("Pith", "", "萨尔贡"))
        self.assertFalse(self.state.stand_ins)

    def test_same_name_can_stand_in_for_two_cards(self):
        first = self.reward("Sharp", "IV", "炎", "灵巧")
        second = self.reward("Sharp", "V", "叙拉古", "突袭")
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(set(self.state.stand_ins), {first["id"], second["id"]})


class Recognition(TestCase):
    def test_short_name_requires_consensus_and_no_confident_conflict(self):
        frame = Mock()
        frame.roi.return_value = [12, 178, 228, 41]
        frame.rows.return_value = [SimpleNamespace(text="E", score=.35)]
        frame.text.side_effect = ["山", "山", "山", "令"]
        self.assertEqual(short_operator(frame), "山")
        self.assertEqual([call.kwargs["roi"][2] for call in frame.text.call_args_list], [36, 50])
        self.assertIsNone(short_operator(frame))
        frame.rows.return_value = [SimpleNamespace(text="令", score=.99)]
        self.assertIsNone(short_operator(frame))
        self.assertEqual(frame.text.call_count, 4)

    def test_dim_outline_needs_both_edges(self):
        image = np.zeros((720, 1280, 3), dtype=np.uint8)
        for side in (-1, 1):
            for dy in range(-35, 36):
                image[360 + dy, 640 + side * (180 - abs(dy))] = 225
            center = facing_outline_center(image, (640, 360))
            if side == -1:
                self.assertIsNone(center)
        self.assertLessEqual(abs(center[0] - 640), 3)
        self.assertLessEqual(abs(center[1] - 360), 3)
