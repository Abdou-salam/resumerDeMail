
import re
import time

import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. PRÉTRAITEMENT ET EXPRESSIONS RÉGULIÈRES
# ============================================================

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n+")

_SUBJECT_LINE = re.compile(
    r"^(objet|sujet|subject|re|fw|fwd|tr)\s*:\s*",
    re.IGNORECASE,
)

_NOISE_PATTERNS = [
    re.compile(
        r"^(ce message|ce courriel|this message|this email|this e-mail)"
        r".{0,200}(confidentiel|confidential|destinataire|intended recipient)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(si vous n'êtes pas|if you are not|si vous avez reçu ce message)",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(pour vous désabonner|se désabonner|unsubscribe)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(envoyé de mon|sent from my)\b",
        re.IGNORECASE,
    ),
]

_COURTESY = re.compile(
    r"^(merci pour|merci de votre|thank you for|thanks for)\b",
    re.IGNORECASE,
)

_MONTHS = (
    r"janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
    r"septembre|octobre|novembre|décembre|decembre|"
    r"january|february|march|april|may|june|july|august|september|"
    r"october|november|december"
)

_DAYS = (
    r"lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday"
)

_ACTION_CUES = re.compile(
    r"\b("
    r"pouvez-vous|pourriez-vous|peux-tu|pourrais-tu|"
    r"merci de|veuillez|je vous prie|besoin de|"
    r"il faut|il faudra|doit|doivent|devra|devront|"
    r"impérativement|urgent\w*|confirme[rz]?|"
    r"valide[rz]?|transmette[rz]?|envoye[rz]?|"
    r"please|could you|can you|would you|"
    r"need|needs|must|should|required|"
    r"confirm|validate|send|submit|"
    r"let me know|action required"
    r")\b",
    re.IGNORECASE,
)

_ASSIGNED_ACTION_CUES = re.compile(
    r"\b("
    r"doit|doivent|devra|devront|"
    r"must|needs to|need to"
    r")\s+(?!être\b|be\b)[a-zà-öø-ÿ]",
    re.IGNORECASE,
)

_DEADLINE_CUES = re.compile(
    r"\b("
    r"avant|d'ici|au plus tard|jusqu'au|jusqu'à|"
    r"à partir du|à compter du|pour le|"
    r"before|by|until|no later than|"
    r"deadline|due date"
    r")\b"
    rf"|\b\d{{1,2}}\s+({_MONTHS})\b"
    rf"|\b({_DAYS})\b"
    r"|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b"
    r"|\b\d{4}-\d{2}-\d{2}\b"
    r"|\b\d{1,2}h(?:\d{2})?\b"
    r"|\b\d{1,2}:\d{2}\b",
    re.IGNORECASE,
)

_DATE_PATTERN = re.compile(
    rf"\b(?:"
    r"\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?"
    r"|\d{4}-\d{2}-\d{2}"
    rf"|\d{{1,2}}\s+(?:{_MONTHS})(?:\s+\d{{4}})?"
    rf"|(?:{_MONTHS})\s+\d{{1,2}}(?:,\s*\d{{4}})?"
    r")\b",
    re.IGNORECASE,
)

_TIME_PATTERN = re.compile(
    r"\b\d{1,2}(?:h\d{2}?|:\d{2})\b",
    re.IGNORECASE,
)

_AMOUNT_PATTERN = re.compile(
    r"(?:"
    r"\d{1,3}(?:[ .,\u00a0]\d{3})+(?:[,.]\d{1,2})?"
    r"|\d+(?:[,.]\d{1,2})?"
    r")\s*(?:€|euros?|EUR|dollars?|USD|£|GBP)"
    r"|(?:€|EUR|USD|£|GBP)\s*\d[\d .,\u00a0]*",
    re.IGNORECASE,
)

_PERCENTAGE_PATTERN = re.compile(
    r"\b\d+(?:[,.]\d+)?\s*%",
)

_DECISION_CUES = re.compile(
    r"\b("
    r"décision|"
    r"a décidé|ont décidé|avait décidé|avaient décidé|"
    r"a confirmé|ont confirmé|avait confirmé|avaient confirmé|"
    r"a validé|ont validé|avait validé|avaient validé|"
    r"a approuvé|ont approuvé|avait approuvé|avaient approuvé|"
    r"a autorisé|ont autorisé|"
    r"a refusé|ont refusé|"
    r"confirme|confirment|"
    r"décide|décident|"
    r"sous réserve de|après réception|après validation|"
    r"à condition que|uniquement si|"
    r"has confirmed|have confirmed|"
    r"has approved|have approved|"
    r"has decided|have decided|"
    r"subject to|provided that|on condition that|"
    r"after approval|after receipt"
    r")\b",
    re.IGNORECASE,
)

_REPLACEMENT_CUES = re.compile(
    r"\b("
    r"finalement|"
    r"en définitive|"
    r"à la place|"
    r"remplacé(?:e|es|s)? par|"
    r"remplace désormais|"
    r"reporter|"
    r"reporté(?:e|es|s)?|"
    r"déplacer|"
    r"déplacé(?:e|es|s)?|"
    r"nouvelle date|"
    r"nouvelle échéance|"
    r"cette échéance est|"
    r"cette date est|"
    r"postponed to|"
    r"rescheduled to|"
    r"replaced by"
    r")\b",
    re.IGNORECASE,
)

# Annulation d'un événement.
_CANCELLATION_CUES = re.compile(
    r"\b("
    r"est annulé(?:e|es|s)?|"
    r"sont annulé(?:e|es|s)?|"
    r"a été annulé(?:e|es|s)?|"
    r"ont été annulé(?:e|es|s)?|"
    r"est supprimé(?:e|es|s)?|"
    r"a été supprimé(?:e|es|s)?|"
    r"n'aura plus lieu|"
    r"ne se tiendra plus|"
    r"is cancelled|"
    r"is canceled|"
    r"has been cancelled|"
    r"has been canceled"
    r")\b",
    re.IGNORECASE,
)

# Références à une information précédente.
_PREVIOUS_INFO_REFERENCE = re.compile(
    r"\b("
    r"cette date|"
    r"cette échéance|"
    r"cette réunion|"
    r"cet événement|"
    r"cette livraison|"
    r"ce rendez-vous|"
    r"cette décision|"
    r"this date|"
    r"this deadline|"
    r"this meeting|"
    r"this event"
    r")\b",
    re.IGNORECASE,
)

_REFERENCE_PATTERN = re.compile(
    r"\b("
    r"référence|réf\.?|dossier|commande|facture|"
    r"ticket|anomalie|anomalies|version|contrat|"
    r"reference|file|order|invoice|issue|"
    r"contract"
    r")\s*(?:n[°o]\s*)?[\w/-]*\d+",
    re.IGNORECASE,
)

_QUANTITY_PATTERN = re.compile(
    r"\b\d+\s+("
    r"anomalie|anomalies|"
    r"ticket|tickets|"
    r"incident|incidents|"
    r"erreur|erreurs|"
    r"bug|bugs|"
    r"problème|problèmes|"
    r"issue|issues|"
    r"defect|defects|"
    r"request|requests"
    r")\b",
    re.IGNORECASE,
)

# Mots trop génériques pour identifier un événement commun.
_GENERIC_EVENT_WORDS = {
    "date",
    "heure",
    "prévue",
    "prévu",
    "initialement",
    "finalement",
    "nouvelle",
    "reportée",
    "reporté",
    "annulée",
    "annulé",
    "remplacée",
    "remplacé",
    "échéance",
    "livraison",
    "this",
    "that",
    "date",
    "event",
}


# ============================================================
# 2. CLASSE PRINCIPALE
# ============================================================

class ExtractiveSummarizer:
    """Résumé extractif multilingue pour les e-mails professionnels."""

    MODEL_NAME = (
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    MIN_WORDS = 4

    POSITION_WEIGHT = 0.35
    ACTION_WEIGHT = 0.65
    ASSIGNED_ACTION_WEIGHT = 1.50

    CRITICAL_WEIGHTS = {
        "date_echeance": 0.90,
        "horaire": 0.35,
        "montant": 0.90,
        "pourcentage": 0.65,
        "action": 0.65,
        "decision_condition": 0.85,
        "reference": 0.70,
        "quantite": 0.70,
    }

    RELEVANCE_WEIGHT = 0.75
    REDUNDANCY_WEIGHT = 0.35
    COVERAGE_RELEVANCE_WEIGHT = 0.15

    def __init__(
        self,
        max_sentences: int = 3,
        device: str | None = None,
    ):
        if max_sentences < 1:
            raise ValueError(
                "max_sentences doit être supérieur ou égal à 1."
            )

        self.max_sentences = max_sentences

        start = time.perf_counter()

        self.model = SentenceTransformer(
            self.MODEL_NAME,
            device=device,
        )

        print(
            f"[EXTRACTIF] Modèle chargé en "
            f"{time.perf_counter() - start:.2f} s"
        )

    # ========================================================
    # 3. RÉSUMÉ
    # ========================================================

    def summarize(self, text: str) -> str:
        if not text or not text.strip():
            raise ValueError("Le texte de l'e-mail est vide.")

        start = time.perf_counter()

        sentences, subject = self._split(text)

        # Résolution des informations explicitement obsolètes.
        sentences = self._resolve_obsolete_sentences(sentences)

        if not sentences:
            return subject or text.strip()

        if len(sentences) <= self.max_sentences:
            selected = sentences

        else:
            embeddings = self.model.encode(
                sentences,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            embeddings = np.asarray(
                embeddings,
                dtype=np.float64,
            )

            centrality = self._centrality(embeddings)

            selected_indices = self._select_sentences(
                sentences=sentences,
                embeddings=embeddings,
                centrality=centrality,
            )

            selected = [
                sentences[index]
                for index in selected_indices
            ]

        summary = "\n".join(selected)

        if subject:
            summary = f"{subject}\n{summary}"

        print(
            f"[EXTRACTIF] {len(selected)} phrase(s) sélectionnée(s) "
            f"sur {len(sentences)} en "
            f"{time.perf_counter() - start:.2f} s"
        )

        return summary.strip()

    # ========================================================
    # 4. PRÉTRAITEMENT
    # ========================================================

    def _split(self, text: str) -> tuple[list[str], str | None]:
        sentences = []
        subject = None

        normalized_text = (
            text.replace("\r\n", "\n")
            .replace("\r", "\n")
        )

        paragraphs = _PARAGRAPH_SPLIT.split(
            normalized_text.strip()
        )

        for paragraph in paragraphs:

            paragraph = re.sub(
                r"\s*\n\s*",
                " ",
                paragraph,
            ).strip()

            if not paragraph:
                continue

            for raw in _SENTENCE_SPLIT.split(paragraph):

                sentence = raw.strip()

                if not sentence:
                    continue

                if sentence.startswith(">"):
                    continue

                if _SUBJECT_LINE.match(sentence):
                    if subject is None:
                        subject = sentence
                    continue

                if self._is_noise(sentence):
                    continue

                words = len(sentence.split())

                has_important_cue = (
                    bool(_ACTION_CUES.search(sentence))
                    or bool(_DEADLINE_CUES.search(sentence))
                )

                if words < self.MIN_WORDS and not has_important_cue:
                    continue

                if words <= 8 and _COURTESY.match(sentence):
                    continue

                sentences.append(sentence)

        return sentences, subject

    @staticmethod
    def _is_noise(sentence: str) -> bool:
        return any(
            pattern.search(sentence)
            for pattern in _NOISE_PATTERNS
        )

    # ========================================================
    # 5. EXTRACTION DES INFORMATIONS CRITIQUES
    # ========================================================

    @staticmethod
    def _critical_features(sentence: str) -> list[str]:

        features = []

        if (
            _DATE_PATTERN.search(sentence)
            or _DEADLINE_CUES.search(sentence)
        ):
            features.append("date_echeance")

        if _TIME_PATTERN.search(sentence):
            features.append("horaire")

        if _AMOUNT_PATTERN.search(sentence):
            features.append("montant")

        if _PERCENTAGE_PATTERN.search(sentence):
            features.append("pourcentage")

        if _ACTION_CUES.search(sentence):
            features.append("action")

        if _DECISION_CUES.search(sentence):
            features.append("decision_condition")

        if _REFERENCE_PATTERN.search(sentence):
            features.append("reference")

        if _QUANTITY_PATTERN.search(sentence):
            features.append("quantite")

        return features

    def _critical_bonus(
        self,
        sentences: list[str],
    ) -> np.ndarray:

        scores = []

        for sentence in sentences:
            features = self._critical_features(sentence)

            score = sum(
                self.CRITICAL_WEIGHTS[feature]
                for feature in features
            )

            scores.append(score)

        return np.asarray(
            scores,
            dtype=np.float64,
        )

    # ========================================================
    # 6. INDICES D'ACTION
    # ========================================================

    def _cue_bonus(
        self,
        sentences: list[str],
    ) -> np.ndarray:

        scores = []

        for sentence in sentences:
            score = 0.0

            if _ACTION_CUES.search(sentence):
                score += self.ACTION_WEIGHT

            scores.append(score)

        return np.asarray(
            scores,
            dtype=np.float64,
        )

    # ========================================================
    # 7. RÉSOLUTION DES INFORMATIONS OBSOLÈTES
    # ========================================================

    @staticmethod
    def _event_words(sentence: str) -> set[str]:
        """Extrait les mots significatifs d'une phrase."""

        words = set(
            re.findall(
                r"\b[a-zà-öø-ÿ]{4,}\b",
                sentence.lower(),
            )
        )

        return words - _GENERIC_EVENT_WORDS

    @classmethod
    def _resolve_obsolete_sentences(
        cls,
        sentences: list[str],
    ) -> list[str]:
        """Écarte les phrases explicitement rendues obsolètes.

        Le traitement est volontairement conservateur.
        Une phrase antérieure n'est supprimée que si une
        relation avec le même événement est identifiable.
        """

        obsolete_indices = set()

        for current_index, current in enumerate(sentences):

            is_replacement = bool(
                _REPLACEMENT_CUES.search(current)
            )

            is_cancellation = bool(
                _CANCELLATION_CUES.search(current)
            )

            if not is_replacement and not is_cancellation:
                continue

            has_reference = bool(
                _PREVIOUS_INFO_REFERENCE.search(current)
            )

            current_words = cls._event_words(current)

            for previous_index in range(
                current_index - 1,
                -1,
                -1,
            ):

                if previous_index in obsolete_indices:
                    continue

                previous = sentences[previous_index]

                has_temporal_information = (
                    bool(_DATE_PATTERN.search(previous))
                    or bool(_TIME_PATTERN.search(previous))
                )

                if not has_temporal_information:
                    continue

                previous_words = cls._event_words(previous)

                common_words = (
                    previous_words & current_words
                )

                # Une référence explicite permet de rattacher
                # la phrase à la date précédente la plus proche.
                if has_reference:
                    obsolete_indices.add(previous_index)
                    break

                # Sans référence explicite, on exige au moins
                # un mot significatif commun.
                if common_words:
                    obsolete_indices.add(previous_index)
                    break

        return [
            sentence
            for index, sentence in enumerate(sentences)
            if index not in obsolete_indices
        ]

    # ========================================================
    # 8. SÉLECTION AVEC COUVERTURE ET DIVERSITÉ
    # ========================================================

    def _select_sentences(
        self,
        sentences: list[str],
        embeddings: np.ndarray,
        centrality: np.ndarray,
    ) -> list[int]:

        n = len(sentences)

        if n <= self.max_sentences:
            return list(range(n))

        features = [
            set(self._critical_features(sentence))
            for sentence in sentences
        ]

        assigned_actions = [
            bool(_ASSIGNED_ACTION_CUES.search(sentence))
            for sentence in sentences
        ]

        positions = np.arange(n)

        position_bonus = (
            self.POSITION_WEIGHT / (1.0 + positions)
        )

        action_bonus = self._cue_bonus(sentences)

        max_centrality = centrality.max()

        if max_centrality > 0:
            normalized_centrality = (
                centrality / max_centrality
            )
        else:
            normalized_centrality = centrality

        relevance = (
            normalized_centrality
            + position_bonus
            + action_bonus
        )

        selected = []
        remaining = set(range(n))
        covered_features = set()

        # Phase 1 : couverture des informations critiques.

        while (
            len(selected) < self.max_sentences
            and remaining
        ):

            best_index = None
            best_score = float("-inf")

            for index in remaining:

                new_features = (
                    features[index] - covered_features
                )

                is_new_assigned_action = (
                    assigned_actions[index]
                )

                if not new_features and not is_new_assigned_action:
                    continue

                information_gain = sum(
                    self.CRITICAL_WEIGHTS[feature]
                    for feature in new_features
                )

                if is_new_assigned_action:
                    information_gain += self.ASSIGNED_ACTION_WEIGHT

                if selected:
                    similarities = (
                        embeddings[index] @ embeddings[selected].T
                    )

                    redundancy = float(
                        np.max(similarities)
                    )
                else:
                    redundancy = 0.0

                score = (
                    information_gain
                    + self.COVERAGE_RELEVANCE_WEIGHT
                    * relevance[index]
                    - self.REDUNDANCY_WEIGHT * redundancy
                )

                if score > best_score:
                    best_score = score
                    best_index = index

            if best_index is None:
                break

            selected.append(best_index)
            remaining.remove(best_index)

            covered_features.update(
                features[best_index]
            )

        # Phase 2 : pertinence et diversité sémantique.

        while (
            len(selected) < self.max_sentences
            and remaining
        ):

            best_index = None
            best_score = float("-inf")

            for index in remaining:

                if selected:
                    similarities = (
                        embeddings[index] @ embeddings[selected].T
                    )

                    redundancy = float(
                        np.max(similarities)
                    )
                else:
                    redundancy = 0.0

                score = (
                    self.RELEVANCE_WEIGHT * relevance[index]
                    - self.REDUNDANCY_WEIGHT * redundancy
                )

                if score > best_score:
                    best_score = score
                    best_index = index

            if best_index is None:
                break

            selected.append(best_index)
            remaining.remove(best_index)

        return sorted(selected)

    # ========================================================
    # 9. CENTRALITÉ PAGERANK
    # ========================================================

    @staticmethod
    def _centrality(
        embeddings: np.ndarray,
        damping: float = 0.85,
        iterations: int = 50,
    ) -> np.ndarray:

        n = len(embeddings)

        if n == 0:
            return np.array(
                [],
                dtype=np.float64,
            )

        if n == 1:
            return np.ones(
                1,
                dtype=np.float64,
            )

        similarity = embeddings @ embeddings.T

        np.fill_diagonal(
            similarity,
            0.0,
        )

        similarity = np.clip(
            similarity,
            0.0,
            None,
        )

        row_sums = similarity.sum(
            axis=1,
            keepdims=True,
        )

        transition = np.divide(
            similarity,
            row_sums,
            out=np.zeros_like(similarity),
            where=row_sums > 0,
        )

        dangling_nodes = row_sums.ravel() == 0

        scores = np.full(
            n,
            1.0 / n,
            dtype=np.float64,
        )

        for _ in range(iterations):

            dangling_mass = scores[dangling_nodes].sum()

            scores = (
                (1.0 - damping) / n
                + damping * (
                    transition.T @ scores
                    + dangling_mass / n
                )
            )

        return scores
