from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


SUPPORTED_LANGUAGES = ("fr", "en")


class Operation(Enum):
    SUMMARY = "summary"
    TRANSLATION = "translation"
    BOTH = "both"


@dataclass(frozen=True)
class EmailResult:
    summary: str | None = None
    translation: str | None = None


class EmailService:
    """Orchestre le résumé et la traduction d'un e-mail."""

    def __init__(
        self,
        summarizer_factory: Callable[[], object],
        translator_factory: Callable[[], object],
    ):
        if not callable(summarizer_factory) or not callable(translator_factory):
            raise TypeError(
                "summarizer_factory et translator_factory doivent être appelables."
            )
        self._summarizer_factory = summarizer_factory
        self._translator_factory = translator_factory

    def process(
        self,
        text: str,
        source: str,
        target: str,
        operation: Operation,
    ) -> EmailResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Le contenu de l'e-mail est vide.")

        if source not in SUPPORTED_LANGUAGES or target not in SUPPORTED_LANGUAGES:
            raise ValueError(
                "Langue non prise en charge. Utilisez 'fr' ou 'en'."
            )

        if not isinstance(operation, Operation):
            raise ValueError("Opération de traitement invalide.")

        if operation is Operation.SUMMARY:
            summary = self._summarize(text, source)
            return EmailResult(summary=summary)

        if operation is Operation.TRANSLATION:
            translation = self._translate(text, source, target)
            return EmailResult(translation=translation)

        summary = self._summarize(text, source)
        translation = (
            None
            if source == target
            else self._translate(summary, source, target)
        )

        return EmailResult(
            summary=summary,
            translation=translation,
        )

    def _summarize(self, text: str, language: str) -> str:
        summarizer = self._summarizer_factory()
        result = summarizer.summarize(
            text,
            language=language,
        )
        if not isinstance(result, str) or not result.strip():
            raise RuntimeError("Le service de résumé a retourné un résultat vide.")
        return result

    def _translate(
        self,
        text: str,
        source: str,
        target: str,
    ) -> str:
        translator = self._translator_factory()
        result = translator.translate(
            text,
            source,
            target,
        )
        if not isinstance(result, str) or not result.strip():
            raise RuntimeError(
                "Le service de traduction a retourné un résultat vide."
            )
        return result