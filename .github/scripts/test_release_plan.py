import unittest
from unittest.mock import patch

from release_plan import next_tag, plan, release_level, version_tuple


class ReleasePlanTests(unittest.TestCase):
    def test_release_levels(self) -> None:
        self.assertIsNone(release_level(["chore(deps): update numpy", "docs: update README"]))
        self.assertEqual(release_level(["perf: reuse FFT buffers"]), "patch")
        self.assertEqual(release_level(["feat: add option", "fix: handle empty input"]), "minor")
        self.assertEqual(release_level(["fix!: change API"]), "major")
        self.assertEqual(release_level(["refactor: change API\n\nBREAKING CHANGE: remove old API"]), "major")

    def test_versions(self) -> None:
        self.assertEqual(next_tag("v1.4.3", "patch"), "v1.4.4")
        self.assertEqual(next_tag("v1.4.3", "minor"), "v1.5.0")
        self.assertEqual(next_tag("v1.4.3", "major"), "v2.0.0")
        for tag in ["vv1.0.5a1", "v1.0.0a1", "v01.0.0"]:
            with self.assertRaises(ValueError):
                version_tuple(tag)

    @patch("release_plan.git")
    def test_plan_ignores_non_release_commits(self, git: unittest.mock.Mock) -> None:
        git.side_effect = ["abc", "v1.4.3\nvv1.0.5a1", "chore(deps): update numpy"]
        self.assertEqual(plan(), ("", "abc", False))

    @patch("release_plan.git")
    def test_plan_and_retry(self, git: unittest.mock.Mock) -> None:
        git.side_effect = ["abc", "v1.4.3", "fix: correct offset", ""]
        self.assertEqual(plan(), ("v1.4.4", "abc", False))
        git.side_effect = ["abc", "v1.4.3", "def"]
        self.assertEqual(plan("v1.4.3"), ("v1.4.3", "def", True))


if __name__ == "__main__":
    unittest.main()
