
from src.models.extractive import ExtractiveSummarizer


def main():
    email = """
Objet : Report de la réunion de validation

Bonjour,

La réunion de validation du projet est initialement prévue
le 03/12/2026 à 10h00.

Après discussion avec l'équipe, nous avons décidé de reporter
la réunion au 05/12/2026 à 14h30.

Cette nouvelle date remplace définitivement la date initiale.

Merci de prendre en compte ce changement dans vos agendas.

Cordialement,
Le chef de projet
"""

    summarizer = ExtractiveSummarizer(max_sentences=3)

    sentences, subject = summarizer._split(email)

    print("\n========== PHRASES DÉTECTÉES ==========")

    for index, sentence in enumerate(sentences, start=1):
        print(f"{index}. {sentence}")
        print(
            "   Informations détectées :",
            summarizer._critical_features(sentence)
        )

    summary = summarizer.summarize(email)

    print("\n========== RÉSUMÉ ==========")
    print(summary)

    print("\n========== CONTRÔLE ==========")

    checks = {
        "Nouvelle date du 05/12/2026": "05/12/2026" in summary,
        "Nouvel horaire de 14h30": "14h30" in summary,
        "Ancienne date du 03/12/2026 absente": "03/12/2026" not in summary,
    }

    for label, result in checks.items():
        print(f"{label} : {'OK' if result else 'À VÉRIFIER'}")


if __name__ == "__main__":
    main()
