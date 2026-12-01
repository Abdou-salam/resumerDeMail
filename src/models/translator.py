import re
import threading
import time

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# Découpe une ligne en phrases (après . ! ?)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


class EmailTranslator:
    MODELS = {
        ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
        ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
    }

    BATCH_SIZE = 8
    MAX_INPUT_TOKENS = 256   # par phrase
    MAX_NEW_TOKENS = 256     # par phrase

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.models = {}
        # Le chargement d'un modèle n'est pas thread-safe : Streamlit exécute
        # chaque session dans son propre thread, mais le traducteur est partagé.
        self._load_lock = threading.Lock()

        print(f"[TRADUCTEUR] Appareil utilisé : {self.device}")

    # ------------------------------------------------------------------
    # Chargement des modèles
    # ------------------------------------------------------------------
    def _load_model(self, model_name: str):
        with self._load_lock:
            if model_name not in self.models:
                print(f"[TRADUCTEUR] Chargement : {model_name}")

                start = time.perf_counter()

                tokenizer = AutoTokenizer.from_pretrained(model_name)
                # low_cpu_mem_usage=False : charge les poids directement, sans
                # passer par des tenseurs "meta" (source de l'erreur
                # "Cannot copy out of meta tensor" au moment du .to()).
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    model_name, low_cpu_mem_usage=False
                )

                model.to(self.device)
                model.eval()

                self.models[model_name] = (tokenizer, model)

                duration = time.perf_counter() - start
                print(f"[TRADUCTEUR] Chargement terminé en {duration:.2f}s")

        return self.models[model_name]

    def _get_model_name(self, source: str, target: str) -> str:
        model_name = self.MODELS.get((source, target))

        if model_name is None:
            raise ValueError("Direction de traduction non supportée.")

        return model_name

    def preload(self, source: str, target: str) -> None:
        if source == target:
            return

        model_name = self._get_model_name(source, target)
        self._load_model(model_name)

        print(f"[PRELOAD] Modèle prêt : {model_name}")

    # ------------------------------------------------------------------
    # Traduction
    # ------------------------------------------------------------------
    def translate(self, text: str, source: str, target: str) -> str:
        if not text or not text.strip():
            raise ValueError("Le texte à traduire est vide.")

        if source == target:
            return text

        model_name = self._get_model_name(source, target)
        tokenizer, model = self._load_model(model_name)

        # 1. Découpage ligne par ligne, puis phrase par phrase
        lines = text.strip().splitlines()
        segments: list[str] = []
        owners: list[int] = []  # index de la ligne d'origine de chaque segment

        for line_index, line in enumerate(lines):
            for sentence in _SENTENCE_SPLIT.split(line.strip()):
                sentence = sentence.strip()
                if sentence:
                    segments.append(sentence)
                    owners.append(line_index)

        # 2. Traduction par lots
        translated = self._translate_segments(segments, tokenizer, model)

        # 3. Recollage en conservant la structure des lignes
        rebuilt: list[list[str]] = [[] for _ in lines]
        for line_index, sentence in zip(owners, translated):
            rebuilt[line_index].append(sentence)

        return "\n".join(" ".join(parts) for parts in rebuilt).strip()

    def _translate_segments(self, segments, tokenizer, model) -> list[str]:
        """Traduit une liste de phrases par lots, en conservant leur ordre."""
        if not segments:
            return []

        start = time.perf_counter()

        # Tri par longueur : limite le padding à l'intérieur de chaque lot
        order = sorted(range(len(segments)), key=lambda i: len(segments[i]))
        results = [""] * len(segments)

        for batch_start in range(0, len(order), self.BATCH_SIZE):
            indices = order[batch_start:batch_start + self.BATCH_SIZE]
            batch = [segments[i] for i in indices]

            inputs = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.MAX_INPUT_TOKENS,
            )

            inputs = {
                key: value.to(self.device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=self.MAX_NEW_TOKENS,
                    num_beams=1,
                    do_sample=False,
                )

            decoded = tokenizer.batch_decode(
                output_ids, skip_special_tokens=True
            )

            for index, translation in zip(indices, decoded):
                results[index] = translation.strip()

        duration = time.perf_counter() - start
        print(
            f"[TRADUCTION] {len(segments)} segments "
            f"en {duration:.2f}s"
        )

        return results