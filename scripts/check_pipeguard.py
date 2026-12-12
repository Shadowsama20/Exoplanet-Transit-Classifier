"""Smoke tests for the installed Pipeguard CLI; no data or ML dependencies needed."""

import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent


class PipeguardTests(unittest.TestCase):
    def scan(self, source):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "training.py"
            path.write_text(dedent(source).lstrip(), encoding="utf-8")
            return subprocess.run(
                ["pipeguard", "--index-split", "src.splitting.group_split", str(path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )

    def test_train_only_fit_is_clean(self):
        result = self.scan("""
            from sklearn.preprocessing import StandardScaler
            from src.splitting import group_split

            train, test = group_split(X, y, groups)
            scaler = StandardScaler().fit(X.iloc[train])
            transformed = scaler.transform(X.iloc[test])
        """)
        self.assertEqual((result.returncode, result.stdout, result.stderr), (0, "", ""))

    def test_fit_before_group_split_is_rejected(self):
        result = self.scan("""
            from sklearn.preprocessing import StandardScaler
            from src.splitting import group_split

            X = StandardScaler().fit_transform(X)
            train, test = group_split(X, y, groups)
        """)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("PG001", result.stdout)
        self.assertEqual(result.stderr, "")

    def test_held_out_fit_is_rejected(self):
        result = self.scan("""
            from sklearn.preprocessing import StandardScaler
            from src.splitting import group_split

            train, test = group_split(X, y, groups)
            StandardScaler().fit(X.iloc[test])
        """)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("PG002", result.stdout)
        self.assertEqual(result.stderr, "")

    def test_invalid_source_is_rejected(self):
        result = self.scan("if\n")
        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("training.py:1:", result.stderr)


if __name__ == "__main__":
    unittest.main()
