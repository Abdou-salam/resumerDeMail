from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum


class Operation(Enum):
    SUMMARY = "summary"
    TRANSLATION = "translation"
    BOTH = "both"


@dataclass(frozen=True)
class EmailResult:
    summary: str | None = None
    translation: str | None = None


class EmailService:
    """Orchestre le résumé et la traduction d'un e-mail.

    Les modèles sont fournis sous forme de fabriques (callables) : ils ne
    sont donc instanciés qu'au moment où une opération en a réellement
    besoin. Le service reste indépendant de Streamlit.
    """

    def __init__(
        self,
        summarizer_factory: Callable[[], object],
        translator_factory: Callable[[], object],
    ):
        self._summarizer_factory = summarizer_factory
        self._translator_factory = translator_factory

    def process(
        self, text: str, source: str, target: str, operation: Operation
    ) -> EmailResult:
        if not text or not text.strip():
            raise ValueError("Le contenu de l'e-mail est vide.")

        if operation is Operation.SUMMARY:
            return EmailResult(summary=self._summarize(text))

        if operation is Operation.TRANSLATION:
            return EmailResult(translation=self._translate(text, source, target))

        summary = self._summarize(text)
        translation = (
            None if source == target
            else self._translate(summary, source, target)
        )
        return EmailResult(summary=summary, translation=translation)

    def _summarize(self, text: str) -> str:
        return self._summarizer_factory().summarize(text)

    def _translate(self, text: str, source: str, target: str) -> str:
        return self._translator_factory().translate(text, source, target)