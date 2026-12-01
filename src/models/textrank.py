import re
import time
import unicodedata

import networkx as nx
import nltk
import numpy as np
from nltk.corpus import stopwords
from nltk.tokenize import sent_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class TextRankSummarizer:
    """
    Résumeur extractif bilingue FR/EN basé sur TextRank et signaux métier.

    Étapes :
    1. Extraction de l'objet et normalisation du texte.
    2. Segmentation en phrases.
    3. Nettoyage et suppression des stopwords.
    4. Vectorisation TF-IDF et calcul des similarités cosinus.
    5. Classement PageRank et calcul du score métier.
    6. Sélection hiérarchisée avec contrôle de redondance.
    """

    SUPPORTED_LANGUAGES = {
        "fr": "french",
        "en": "english",
    }

    # Pondération des scores.
    PAGERANK_WEIGHT = 0.35
    BUSINESS_WEIGHT = 0.65

    # Plafond métier réaliste pour éviter d'écraser les scores sur [0, 1].
    BUSINESS_SCORE_CAP = 2.40

    # Seuil de similarité TF-IDF au-delà duquel une phrase est jugée redondante.
    REDUNDANCY_SIMILARITY_THRESHOLD = 0.75

    # Importance des caractéristiques métier.
    BUSINESS_FEATURE_WEIGHTS = {
        "deadline": 1.25,
        "amount": 1.05,
        "decision": 1.05,
        "date": 0.85,
        "action": 0.90,
        "reference": 0.75,
        "quantity": 0.75,
        "percentage": 0.65,
    }

    PRIORITY_FEATURES = (
        "deadline",
        "amount",
        "decision",
        "action",
        "reference",
        "quantity",
        "percentage",
    )

    # Détection des informations métier.
    BUSINESS_PATTERNS = {
        "date": [
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",
            r"\b\d{4}-\d{2}-\d{2}\b",
            r"\b\d{1,2}\s+(?:janvier|février|mars|avril|mai|juin|"
            r"juillet|août|septembre|octobre|novembre|décembre)"
            r"(?:\s+\d{4})?\b",
            r"\b(?:january|february|march|april|may|june|july|"
            r"august|september|october|november|december)\s+"
            r"\d{1,2}(?:st|nd|rd|th)?(?:,?\s+\d{4})?\b",
        ],
        "deadline": [
            r"\b(?:avant le|au plus tard le|d'ici le|pour le|"
            r"échéance le|deadline le|jusqu'au)\b",
            r"\b(?:before|by|no later than|deadline on|"
            r"due by|due on|until)\b",
        ],
        "amount": [
            r"(?:\d[\d\s.,]*\s?(?:€|euros?|EUR))",
            r"(?:(?:€|EUR)\s?\d[\d\s.,]*)",
            r"(?:\d[\d\s.,]*\s?(?:dollars?|\$|USD))",
            r"(?:(?:\$|USD)\s?\d[\d\s.,]*)",
        ],
        "percentage": [
            r"\b\d+(?:[.,]\d+)?\s?%",
            r"\b\d+(?:[.,]\d+)?\s?(?:pour cent|percent)\b",
        ],
        "reference": [
            r"\b[A-Z]{2,}-[A-Z0-9]+(?:-[A-Z0-9]+)*\b",
            r"\b[A-Z]{2,}\d{2,}\b",
        ],
        "quantity": [
            r"\b\d+\s+(?:anomalies|erreurs|tâches|jours|semaines|mois|"
            r"personnes|éléments|fichiers|projets|issues|"
            r"errors|tasks|days|weeks|months|people|items|files|projects)\b",
        ],
        "action": [
            r"\b(?:doit|doivent|devra|devront|est chargé de|"
            r"sont chargés de|prévoit de|prévoient de|merci de|"
            r"pouvez-vous|pourriez-vous|veuillez)\b",
            r"\b(?:must|should|shall|needs to|need to|"
            r"is responsible for|are responsible for|"
            r"has to|have to|please)\b",
        ],
        "decision": [
            r"\b(?:a confirmé|ont confirmé|a décidé|ont décidé|"
            r"a validé|ont validé|sera reporté|est reporté|annulé|"
            r"à condition que|sous réserve de|après validation)\b",
            r"\b(?:confirmed that|decided that|approved|"
            r"has approved|have approved|will be postponed|postponed|"
            r"cancelled|canceled|provided that|subject to|after approval)\b",
        ],
    }

    def __init__(
        self,
        max_sentences: int = 5,
        damping_factor: float = 0.85,
        min_similarity: float = 0.0,
    ):
        if max_sentences < 1:
            raise ValueError("max_sentences doit être supérieur à 0.")

        if not 0 < damping_factor < 1:
            raise ValueError("damping_factor doit être compris entre 0 et 1.")

        if not 0 <= min_similarity <= 1:
            raise ValueError("min_similarity doit être compris entre 0 et 1.")

        self.max_sentences = max_sentences
        self.damping_factor = damping_factor
        self.min_similarity = min_similarity

        self._ensure_nltk_resources()

        self.stopwords = {
            code: set(stopwords.words(nltk_language))
            for code, nltk_language in self.SUPPORTED_LANGUAGES.items()
        }

        print("[TEXTRANK] Modèle initialisé.")
        print(f"[TEXTRANK] Nombre maximal de phrases : {max_sentences}")

    def _ensure_nltk_resources(self) -> None:
        """Vérifie la disponibilité des ressources NLTK nécessaires."""
        try:
            nltk.data.find("corpora/stopwords")
        except LookupError as exc:
            raise RuntimeError(
                "Ressource NLTK 'stopwords' introuvable. "
                "Installez-la avec : python -m nltk.downloader stopwords"
            ) from exc

        for tokenizer_path in (
            "tokenizers/punkt_tab",
            "tokenizers/punkt",
        ):
            try:
                nltk.data.find(tokenizer_path)
                return
            except LookupError:
                continue

        raise RuntimeError(
            "Ressource NLTK de segmentation de phrases ('punkt_tab' ou 'punkt') introuvable. "
            "Installez-la avec : python -m nltk.downloader punkt_tab"
        )

    def _normalize_text(self, text: str) -> str:
        """Normalise les espaces et retours à la ligne sans perdre le sens."""
        normalized = unicodedata.normalize("NFKC", text)
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        normalized = re.sub(r"[ \t]+", " ", normalized)
        normalized = re.sub(r"\n{2,}", "\n", normalized)
        return normalized.strip()

    def _extract_subject(
        self,
        text: str,
    ) -> tuple[str | None, str]:
        """Extrait l'objet de l'e-mail lorsqu'il est présent."""
        pattern = r"^\s*(?:objet|subject)\s*:\s*(.+?)(?:\n|$)"
        match = re.search(pattern, text, flags=re.IGNORECASE)

        if not match:
            return None, text

        subject = match.group(1).strip()
        body = (text[: match.start()] + text[match.end() :]).strip()
        return subject, body

    def _clean_sentence(
        self,
        sentence: str,
        language: str,
    ) -> str:
        """Nettoie une phrase pour la vectorisation TF-IDF."""
        cleaned = unicodedata.normalize("NFKC", sentence.lower())
        cleaned = re.sub(r"[^\w\s]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()

        words = cleaned.split()
        filtered_words = [
            word for word in words if word not in self.stopwords[language]
        ]

        return " ".join(filtered_words)

    def _detect_business_features(
        self,
        sentence: str,
    ) -> dict[str, bool]:
        """Détecte les informations métier présentes dans une phrase."""
        return {
            feature: any(
                re.search(pattern, sentence, flags=re.IGNORECASE)
                for pattern in patterns
            )
            for feature, patterns in self.BUSINESS_PATTERNS.items()
        }

    def _calculate_business_score(
        self,
        sentence: str,
    ) -> float:
        """Calcule l'importance métier normalisée sur [0, 1]."""
        features = self._detect_business_features(sentence)

        raw_score = sum(
            self.BUSINESS_FEATURE_WEIGHTS[feature]
            for feature, detected in features.items()
            if detected
        )

        if raw_score <= 0.0 or self.BUSINESS_SCORE_CAP <= 0.0:
            return 0.0

        return min(1.0, raw_score / self.BUSINESS_SCORE_CAP)

    def _has_priority_business_feature(
        self,
        sentence: str,
    ) -> bool:
        """Identifie les phrases contenant une information métier prioritaire."""
        features = self._detect_business_features(sentence)
        return any(features[feature] for feature in self.PRIORITY_FEATURES)

    def _combine_scores(
        self,
        pagerank_scores: dict[int, float],
        sentences: list[str],
    ) -> dict[int, float]:
        """Combine les scores PageRank normalisés et le score métier."""
        pagerank_values = np.array(
            [pagerank_scores[i] for i in range(len(sentences))],
            dtype=float,
        )

        business_values = np.array(
            [self._calculate_business_score(sentence) for sentence in sentences],
            dtype=float,
        )

        minimum = pagerank_values.min()
        maximum = pagerank_values.max()

        if maximum == minimum:
            normalized_pagerank = np.full(len(sentences), 0.5, dtype=float)
        else:
            normalized_pagerank = (pagerank_values - minimum) / (maximum - minimum)

        combined_values = (
            self.PAGERANK_WEIGHT * normalized_pagerank
            + self.BUSINESS_WEIGHT * business_values
        )

        return {
            index: float(score) for index, score in enumerate(combined_values)
        }

    def _split_sentences(
        self,
        text: str,
        language: str,
    ) -> list[str]:
        """Découpe le texte en phrases en tenant compte des sauts de ligne."""
        nltk_language = self.SUPPORTED_LANGUAGES[language]
        blocks = [block.strip() for block in text.split("\n") if block.strip()]

        sentences: list[str] = []
        for block in blocks:
            for sentence in sent_tokenize(block, language=nltk_language):
                cleaned = re.sub(r"\s+", " ", sentence).strip()
                if cleaned:
                    sentences.append(cleaned)

        return sentences

    def _build_similarity_matrix(
        self,
        sentences: list[str],
        language: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Construit :
        - la matrice de similarité filtrée pour le graphe PageRank,
        - la matrice brute de similarité cosinus pour le contrôle de redondance.
        """
        cleaned_sentences = [
            self._clean_sentence(sentence, language) for sentence in sentences
        ]

        vectorizer = TfidfVectorizer()

        try:
            sentence_vectors = vectorizer.fit_transform(cleaned_sentences)
        except ValueError:
            empty_matrix = np.zeros((len(sentences), len(sentences)), dtype=float)
            return empty_matrix, empty_matrix

        raw_similarity = cosine_similarity(sentence_vectors)
        np.fill_diagonal(raw_similarity, 0.0)

        graph_similarity = raw_similarity.copy()
        if self.min_similarity > 0.0:
            graph_similarity[graph_similarity < self.min_similarity] = 0.0

        return graph_similarity, raw_similarity

    def _rank_sentences(
        self,
        similarity_matrix: np.ndarray,
    ) -> dict[int, float]:
        """Classe les phrases avec l'algorithme PageRank."""
        graph = nx.from_numpy_array(similarity_matrix)
        return nx.pagerank(
            graph,
            alpha=self.damping_factor,
            weight="weight",
        )

    def _is_redundant(
        self,
        candidate_index: int,
        selected_indices: list[int],
        raw_similarity: np.ndarray,
    ) -> bool:
        """Vérifie si une phrase candidate est trop proche d'une phrase déjà retenue."""
        if not selected_indices:
            return False

        max_sim = max(
            float(raw_similarity[candidate_index, chosen_idx])
            for chosen_idx in selected_indices
        )
        return max_sim >= self.REDUNDANCY_SIMILARITY_THRESHOLD

    def _select_sentences(
        self,
        sentences: list[str],
        scores: dict[int, float],
        raw_similarity: np.ndarray,
    ) -> list[int]:
        """Sélectionne les meilleures phrases sans redondance excessive."""
        ranked_indices = sorted(
            scores,
            key=lambda idx: (-scores[idx], idx),
        )

        priority_ranked = [
            idx
            for idx in ranked_indices
            if self._has_priority_business_feature(sentences[idx])
        ]

        selected: list[int] = []

        # 1. Sélectionner en priorité les phrases métier critiques les mieux notées.
        for idx in priority_ranked:
            if len(selected) >= self.max_sentences:
                break
            if not self._is_redundant(idx, selected, raw_similarity):
                selected.append(idx)

        # 2. Compléter avec les meilleures phrases restantes non redondantes.
        for idx in ranked_indices:
            if len(selected) >= self.max_sentences:
                break
            if idx not in selected and not self._is_redundant(
                idx, selected, raw_similarity
            ):
                selected.append(idx)

        # 3. Secours : si le filtre anti-redondance a été trop restrictif, compléter.
        if len(selected) < min(self.max_sentences, len(sentences)):
            for idx in ranked_indices:
                if len(selected) >= self.max_sentences:
                    break
                if idx not in selected:
                    selected.append(idx)

        selected.sort()
        return selected

    def summarize(
        self,
        text: str,
        language: str = "fr",
    ) -> str:
        """Génère un résumé extractif fidèle de l'e-mail."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Le contenu de l'e-mail est vide.")

        if language not in self.SUPPORTED_LANGUAGES:
            raise ValueError(
                "Langue non prise en charge. Utilisez 'fr' ou 'en'."
            )

        start = time.perf_counter()

        normalized_text = self._normalize_text(text)
        subject, body = self._extract_subject(normalized_text)
        sentences = self._split_sentences(body, language)

        if not sentences:
            return normalized_text

        if len(sentences) <= self.max_sentences:
            summary_sentences = sentences
        else:
            graph_similarity, raw_similarity = self._build_similarity_matrix(
                sentences,
                language,
            )
            pagerank_scores = self._rank_sentences(graph_similarity)
            scores = self._combine_scores(pagerank_scores, sentences)
            selected_indices = self._select_sentences(
                sentences,
                scores,
                raw_similarity,
            )
            summary_sentences = [sentences[i] for i in selected_indices]

        summary_parts: list[str] = []

        if subject:
            subject_label = "Objet : " if language == "fr" else "Subject: "
            summary_parts.append(f"{subject_label}{subject}")

        summary_parts.extend(summary_sentences)
        summary = "\n".join(summary_parts)

        duration = time.perf_counter() - start
        print(
            f"[TEXTRANK] {len(sentences)} phrase(s) analysée(s), "
            f"{len(summary_sentences)} sélectionnée(s) "
            f"en {duration:.3f} seconde(s)."
        )

        return summary