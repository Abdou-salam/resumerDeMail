import re
import time
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class EmailSummarizer:
    MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"
    SUPPORTED_LANGUAGES = ("fr", "en")

    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or self.MODEL_NAME
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.last_metrics: dict[str, float | int | str] = {}

        print(f"[SUMMARIZER] Appareil utilisé : {self.device}")
        print(f"[SUMMARIZER] Threads PyTorch : {torch.get_num_threads()}")

        start = time.perf_counter()

        print("[SUMMARIZER] Chargement du tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        print("[SUMMARIZER] Chargement du modèle...")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)

        self.model.to(self.device)
        self.model.eval()

        load_time = time.perf_counter() - start
        self.last_metrics["load_time"] = load_time
        print(f"[SUMMARIZER] Modèle chargé en {load_time:.2f} secondes.")

    def summarize(self, text: str, language: str = "fr") -> str:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Le texte de l'e-mail est vide.")

        if language not in self.SUPPORTED_LANGUAGES:
            raise ValueError(
                "Langue non prise en charge. Utilisez 'fr' ou 'en'."
            )

        total_start = time.perf_counter()
        cleaned_text = re.sub(r"\s+", " ", text.strip())

        # Mesure de la tokenisation
        tok_start = time.perf_counter()
        inputs = self.tokenizer(
            cleaned_text,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        )
        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }
        tokenization_time = time.perf_counter() - tok_start
        input_tokens = int(inputs["input_ids"].shape[1])

        print(f"[SUMMARIZER] Langue : {language} | Tokens : {input_tokens}")
        print(f"[SUMMARIZER] Tokenisation : {tokenization_time:.3f} s")

        # Mesure de la génération
        gen_start = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=96,
                num_beams=1,
                do_sample=False,
            )
        generation_time = time.perf_counter() - gen_start
        print(f"[SUMMARIZER] Génération : {generation_time:.3f} s")

        summary = self.tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        ).strip()

        if not summary:
            raise RuntimeError("Le modèle de résumé a retourné un résultat vide.")

        total_time = time.perf_counter() - total_start
        self.last_metrics.update(
            {
                "language": language,
                "input_tokens": input_tokens,
                "tokenization_time": tokenization_time,
                "generation_time": generation_time,
                "total_time": total_time,
            }
        )
        print(f"[SUMMARIZER] Temps total : {total_time:.3f} s")

        return summary