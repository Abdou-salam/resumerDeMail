
from src.models.extractive import ExtractiveSummarizer


def main():
    email = """
Objet : Comparaison des dates de livraison

Bonjour,

La première livraison est prévue le 05/12/2026.

La seconde livraison est prévue le 12/12/2026.

Ces deux échéances sont distinctes et doivent être respectées.

Cordialement,
Le chef de projet
"""

    summarizer = ExtractiveSummarizer(max_sentences=3)
    summary = summarizer.summarize(email)

    print("\n========== RÉSUMÉ ==========")
    print(summary)

    print("\n========== CONTRÔLE ==========")

    checks = {
        "Première échéance conservée": "05/12/2026" in summary,
        "Seconde échéance conservée": "12/12/2026" in summary,
    }

    for label, result in checks.items():
        print(f"{label} : {'OK' if result else 'ÉCHEC'}")

    if all(checks.values()):
        print("\nTEST RÉUSSI : les deux échéances distinctes sont conservées.")
    else:
        print("\nTEST ÉCHOUÉ : une échéance pertinente a été perdue.")


if __name__ == "__main__":
    main()
