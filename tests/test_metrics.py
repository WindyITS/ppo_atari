"""Episode records and their summary (win rate, timeouts)."""

import unittest

from pong_rl.metrics import Episode, summarize_episodes


class ReportingTests(unittest.TestCase):
    def test_positive_timeout_is_not_a_win_and_termination_takes_precedence(self):
        episodes = [Episode(10, 7, 5, False, True), Episode(20, 3, 5, True, True),
                    Episode(30, -4, 5, True, False), Episode(40, 0, 5, True, False)]
        result = summarize_episodes(episodes)
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["losses"], 1)
        self.assertEqual(result["draws"], 1)
        self.assertEqual(result["timeouts"], 1)
        self.assertEqual(result["positive_timeouts"], 1)
        self.assertEqual(result["completed_win_rate"], 1 / 3)
        self.assertEqual(result["positive_return_fraction"], 0.5)
        self.assertEqual(result["timeout_fraction"], 0.25)

    def test_no_completed_games_has_no_defined_win_rate(self):
        result = summarize_episodes([Episode(5, 10, 5, False, True)])
        self.assertIsNone(result["completed_win_rate"])
        self.assertEqual(result["positive_return_fraction"], 1)


if __name__ == "__main__":
    unittest.main()
