
from src.models.extractive import ExtractiveSummarizer


def main():
    summarizer = ExtractiveSummarizer(max_sentences=3)

    email = """
Objet : Validation du projet

Bonjour,

La direction a confirmé que le déploiement pourra avoir lieu
après réception et validation du rapport.

La mise en production est prévue le 15/12/2026 à 14h30.
Pouvez-vous transmettre le rapport avant le 10/12/2026 ?

Cordialement,
L'équipe projet
"""

    sentences, subject = summarizer._split(email)

    print("\n========== OBJET ==========")
    print(subject)

    print("\n========== PHRASES DÉTECTÉES ==========")
    for index, sentence in enumerate(sentences, start=1):
        print(f"{index}. {sentence}")

    assert len(sentences) == 3, (
        f"3 phrases attendues, {len(sentences)} obtenues."
    )

    assert any(
        "après réception et validation du rapport" in sentence
        for sentence in sentences
    ), "La phrase de condition de déploiement a été coupée."

    assert subject is not None
    assert "Validation du projet" in subject

    print("\nTEST DE PRÉTRAITEMENT : RÉUSSI")


if __name__ == "__main__":
    main()
