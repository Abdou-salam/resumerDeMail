
from src.models.extractive import ExtractiveSummarizer


def main():
    examples = [
        "La mise en production est prévue le 15/12/2026 à 14h30.",
        "Le budget validé est de 12 500 euros.",
        "Pouvez-vous transmettre le rapport avant le 10/12/2026 ?",
        "La direction a confirmé le déploiement après validation du rapport.",
        "Les 3 anomalies du module de facturation doivent être corrigées.",
        "Le taux de réussite attendu est de 95 %.",
    ]

    print("\n========== DÉTECTION DES INFORMATIONS ==========")

    for sentence in examples:
        features = ExtractiveSummarizer._critical_features(sentence)

        print(f"\nPhrase : {sentence}")
        print(f"Informations détectées : {features}")

        assert features, f"Aucune information détectée : {sentence}"

    print("\nTEST DES INFORMATIONS CRITIQUES : RÉUSSI")


if __name__ == "__main__":
    main()
