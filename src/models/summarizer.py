
import re
import time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


class EmailSummarizer:
    MODEL_NAME = "csebuetnlp/mT5_multilingual_XLSum"

    def __init__(self):
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        print(f"[SUMMARIZER] Appareil utilisé : {self.device}")
        print(f"[SUMMARIZER] Threads PyTorch : {torch.get_num_threads()}")

        start = time.perf_counter()

        print("[SUMMARIZER] Chargement du tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.MODEL_NAME)

        print("[SUMMARIZER] Chargement du modèle...")
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.MODEL_NAME)

        self.model.to(self.device)
        self.model.eval()

        duration = time.perf_counter() - start
        print(f"[SUMMARIZER] Modèle chargé en {duration:.2f} secondes.")

    def summarize(self, text: str) -> str:
        if not text or not text.strip():
            raise ValueError("Le texte de l'e-mail est vide.")

        cleaned_text = re.sub(r"\s+", " ", text.strip())

        # Mesure de la tokenisation
        start = time.perf_counter()

        inputs = self.tokenizer(
            cleaned_text,
            return_tensors="pt",
            max_length=512,
            truncation=True
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        tokenization_time = time.perf_counter() - start
        input_tokens = inputs["input_ids"].shape[1]

        print(f"[SUMMARIZER] Nombre de tokens : {input_tokens}")
        print(f"[SUMMARIZER] Tokenisation : {tokenization_time:.2f} s")

        # Mesure de la génération
        start = time.perf_counter()

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=64,
                num_beams=1,
                do_sample=False
            )

        generation_time = time.perf_counter() - start

        print(
            f"[SUMMARIZER] Génération : {generation_time:.2f} s"
        )

        summary = self.tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False
        )

        print(
            f"[SUMMARIZER] Temps total : "
            f"{tokenization_time + generation_time:.2f} s"
        )

        return summary.strip()
