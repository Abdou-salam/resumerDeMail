
import unittest

from src.services.email_service import EmailService, EmailResult, Operation


class FakeSummarizer:
    def summarize(self, text: str, language: str = "fr") -> str:
        return "Résumé : " + text


class FakeTranslator:
    def translate(self, text, source, target):
        return f"[{source}->{target}] {text}"


class EmailServiceTests(unittest.TestCase):

    def setUp(self):
        self.summarizer_calls = 0
        self.translator_calls = 0

        def summarizer_factory():
            self.summarizer_calls += 1
            return FakeSummarizer()

        def translator_factory():
            self.translator_calls += 1
            return FakeTranslator()

        self.service = EmailService(
            summarizer_factory,
            translator_factory,
        )

    def test_summary_only(self):
        result = self.service.process(
            "Bonjour, voici le message.",
            "fr",
            "en",
            Operation.SUMMARY,
        )

        self.assertEqual(
            result,
            EmailResult(summary="Résumé : Bonjour, voici le message."),
        )
        self.assertEqual(self.summarizer_calls, 1)
        self.assertEqual(self.translator_calls, 0)

    def test_translation_only(self):
        result = self.service.process(
            "Bonjour.",
            "fr",
            "en",
            Operation.TRANSLATION,
        )

        self.assertEqual(result.translation, "[fr->en] Bonjour.")
        self.assertIsNone(result.summary)
        self.assertEqual(self.summarizer_calls, 0)
        self.assertEqual(self.translator_calls, 1)

    def test_summary_then_translation(self):
        result = self.service.process(
            "Bonjour, voici le message.",
            "fr",
            "en",
            Operation.BOTH,
        )

        self.assertEqual(
            result.summary,
            "Résumé : Bonjour, voici le message.",
        )
        self.assertEqual(
            result.translation,
            "[fr->en] Résumé : Bonjour, voici le message.",
        )
        self.assertEqual(self.summarizer_calls, 1)
        self.assertEqual(self.translator_calls, 1)

    def test_same_language_does_not_translate(self):
        result = self.service.process(
            "Bonjour.",
            "fr",
            "fr",
            Operation.BOTH,
        )

        self.assertEqual(result.summary, "Résumé : Bonjour.")
        self.assertIsNone(result.translation)
        self.assertEqual(self.summarizer_calls, 1)
        self.assertEqual(self.translator_calls, 0)

    def test_empty_email_raises_error(self):
        with self.assertRaises(ValueError):
            self.service.process(
                "",
                "fr",
                "en",
                Operation.SUMMARY,
            )

        self.assertEqual(self.summarizer_calls, 0)
        self.assertEqual(self.translator_calls, 0)


if __name__ == "__main__":
    unittest.main()
