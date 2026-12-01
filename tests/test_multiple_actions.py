
from src.models.extractive import ExtractiveSummarizer


def main():
    email = """
Objet : Suivi des actions du projet

Bonjour,

Dans le cadre de la préparation de la mise en production,
plusieurs actions doivent être réalisées cette semaine.

Marie doit finaliser le dossier de migration avant le 05/12/2026.

Thomas doit vérifier les tests techniques et transmettre
son rapport avant le 06/12/2026.

Sophie doit envoyer la documentation actualisée à l'équipe
avant le 07/12/2026.

Karim doit corriger les 3 anomalies du module de facturation
avant le 08/12/2026.

Cordialement,
Le chef de projet
"""

    expected_owners = [
        "Marie",
        "Thomas",
        "Sophie",
        "Karim",
    ]

    # Quatre phrases au maximum pour tester la sélection.
    summarizer = ExtractiveSummarizer(max_sentences=4)

    sentences, subject = summarizer._split(email)

    print("\n========== PHRASES DÉTECTÉES ==========")

    for index, sentence in enumerate(sentences, start=1):
        features = summarizer._critical_features(sentence)

        print(f"\n{index}. {sentence}")
        print(f"   Informations détectées : {features}")

    summary = summarizer.summarize(email)

    print("\n========== E-MAIL ORIGINAL ==========")
    print(email)

    print("\n========== RÉSUMÉ ==========")
    print(summary)

    print("\n========== CONTRÔLE DES RESPONSABLES ==========")

    missing_owners = []

    for owner in expected_owners:
        present = owner.lower() in summary.lower()

        print(
            f"{owner} : "
            f"{'CONSERVÉ' if present else 'OMIS'}"
        )

        if not present:
            missing_owners.append(owner)

    if not missing_owners:
        print("\nTEST RÉUSSI : les quatre responsables sont conservés.")
    else:
        print(
            "\nPOINTS À AMÉLIORER : responsables omis : "
            + ", ".join(missing_owners)
        )


if __name__ == "__main__":
    main()
