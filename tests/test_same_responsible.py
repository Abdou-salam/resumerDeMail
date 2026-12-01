
from src.models.extractive import ExtractiveSummarizer


def main():
    email = """
Objet : Actions à réaliser avant la mise en production

Bonjour,

Dans le cadre de la préparation de la mise en production,
plusieurs tâches doivent être terminées cette semaine.

Alice doit finaliser le dossier de migration avant le 05/12/2026.

Alice doit vérifier les tests techniques et transmettre
le rapport de validation avant le 06/12/2026.

Alice doit envoyer la documentation actualisée à l'équipe
avant le 07/12/2026.

Cordialement,
Le chef de projet
"""

    expected_actions = [
        "finaliser le dossier de migration",
        "vérifier les tests techniques",
        "envoyer la documentation actualisée",
    ]

    summarizer = ExtractiveSummarizer(max_sentences=3)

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

    print("\n========== CONTRÔLE DES ACTIONS ==========")

    missing_actions = []

    for action in expected_actions:
        present = action.lower() in summary.lower()

        print(
            f"{action} : "
            f"{'CONSERVÉE' if present else 'OMISE'}"
        )

        if not present:
            missing_actions.append(action)

    if not missing_actions:
        print("\nTEST RÉUSSI : les trois tâches sont conservées.")
    else:
        print(
            "\nPOINTS À AMÉLIORER : tâches omises : "
            + ", ".join(missing_actions)
        )


if __name__ == "__main__":
    main()
