from pathlib import Path
import unittest

from app.sign_matcher import _SIGN_ALIASES, find_best_sign_matches, normalize_word


class SignMatcherTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        video_dir = Path(__file__).resolve().parents[1] / "app" / "static" / "sign_videos"
        cls.sign_videos = {
            normalize_word(path.stem): path
            for path in sorted(video_dir.glob("*.mp4"))
        }

    def test_all_directory_words_match_exactly(self) -> None:
        self.assertEqual(len(self.sign_videos), 102)
        for word, path in self.sign_videos.items():
            match, _, exact = find_best_sign_matches(word, self.sign_videos)
            self.assertEqual(match, path)
            self.assertTrue(exact, f"Expected exact match for {word}")

    def test_same_meaning_and_spelling_aliases_match_canonical_sign(self) -> None:
        for alias, target in _SIGN_ALIASES.items():
            match, _, _ = find_best_sign_matches(alias, self.sign_videos)
            self.assertIsNotNone(match, f"Alias {alias!r} did not match {target!r}")
            self.assertEqual(normalize_word(match.stem), normalize_word(target))

        for query in (
            "korbani eid",
            "kurbani eid",
            "Korbani Eid",
            "Kurbani Eid",
            "কোরবানি ঈদ",
            "কুরবানি ঈদ",
            "কোরবানী ঈদ",
            "কুরবানী ঈদ",
            "ঈদুল আযহা",
        ):
            match, _, _ = find_best_sign_matches(query, self.sign_videos)
            self.assertIsNotNone(match, f"Query {query!r} should match কোরবানি ঈদ")
            self.assertEqual(normalize_word(match.stem), "কোরবানি ঈদ")

    def test_out_of_directory_words_and_sentences_are_rejected(self) -> None:
        oov_queries = [
            "চলা",
            "ভাত খাই",
            "আমি ভালো আছি",
            "আসসালামু আলাইকুম",
            "কেমন আছেন",
            "ধন্যবাদ",
            "আকাশ",
            "হ্যালো",
            "পাখি",
            "গাছ",
            "চাঁদ",
            "সূর্য",
            "বিড়াল",
            "গাধা",
            "রেলগাড়ি",
            "নদী",
            "ফুল",
            "বৃষ্টি",
            "সময়",
            "ভালোবাসা",
            "কষ্ট",
            "সুন্দর",
            "বাড়ি",
            "গাড়ি",
            "চেয়ার",
            "টেবিল",
            "দরজা",
            "জানালা",
            "জাম",
            "লিচু",
            "hello",
            "car",
            "train",
            "sky",
            "tree",
            "cat",
            "dog",
            "thanks",
            "sorry",
        ]
        for query in oov_queries:
            match, suggestions, exact = find_best_sign_matches(query, self.sign_videos)
            self.assertIsNone(
                match,
                f"OOV query {query!r} falsely matched {match.stem if match else None}",
            )
            self.assertFalse(exact)
            self.assertTrue(len(suggestions) > 0)


if __name__ == "__main__":
    unittest.main()
