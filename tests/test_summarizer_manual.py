
from src.models.extractive import ExtractiveSummarizer


email = """
Objet : Validation du projet et livraison des documents

Bonjour,

Dans le cadre du projet de migration de notre application,
nous avons terminé la phase de développement et les premiers tests
techniques sont concluants.

La mise en production est prévue le 15/12/2026 à 14h30.
Pouvez-vous nous transmettre le rapport de validation avant le 10/12/2026 ?

Le budget validé pour cette opération est de 12 500 euros.
La direction a confirmé que le déploiement pourra avoir lieu
après réception et validation du rapport.

Merci également de vérifier que les 3 anomalies identifiées
dans le module de facturation ont bien été corrigées.

Cordialement,
L'équipe projet
"""


def main():
    summarizer = ExtractiveSummarizer(max_sentences=5)

    summary = summarizer.summarize(email)

    print("\n========== E-MAIL ORIGINAL ==========")
    print(email)

    print("\n========== RÉSUMÉ ==========")
    print(summary)


if __name__ == "__main__":
    main()
