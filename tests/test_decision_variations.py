
from src.models.extractive import ExtractiveSummarizer


EMAILS = [
    {
        "name": "Cas 1 - Finalement",
        "text": """
Objet : Changement de réunion

La réunion est prévue le 03/12/2026 à 10h00.
Finalement, la réunion est reportée au 05/12/2026 à 14h30.
""",
        "obsolete": "03/12/2026",
        "current": "05/12/2026",
    },
    {
        "name": "Cas 2 - Remplacement explicite",
        "text": """
Objet : Nouvelle échéance

La livraison doit avoir lieu avant le 08/12/2026.
Après révision du planning, cette échéance est remplacée
par le 12/12/2026.
""",
        "obsolete": "08/12/2026",
        "current": "12/12/2026",
    },
    {
        "name": "Cas 3 - Annulation",
        "text": """
Objet : Annulation de la réunion

La réunion est initialement prévue le 09/12/2026.
Cette réunion est annulée et une nouvelle date sera communiquée.
""",
        "obsolete": "09/12/2026",
        "current": None,
    },
]


def main():
    summarizer = ExtractiveSummarizer(max_sentences=3)

    for email in EMAILS:
        print("\n" + "=" * 55)
        print(email["name"])

        summary = summarizer.summarize(email["text"])

        print("\nRésumé :")
        print(summary)

        obsolete = email["obsolete"]
        current = email["current"]

        print("\nContrôles :")

        if current:
            print(
                f"Nouvelle information ({current}) : "
                f"{'CONSERVÉE' if current in summary else 'OMISE'}"
            )
        else:
            print("Aucune nouvelle date attendue.")

        print(
            f"Ancienne information ({obsolete}) : "
            f"{'PRÉSENTE' if obsolete in summary else 'ABSENTE'}"
        )


if __name__ == "__main__":
    main()
