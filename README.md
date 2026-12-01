# 📧 MailSummarizer

**MailSummarizer** est une application web développée avec Python et Streamlit permettant de résumer et de traduire des e-mails en français et en anglais.

L'objectif est de faciliter la lecture des e-mails professionnels en mettant en évidence les informations essentielles : demandes, actions, échéances, décisions, montants, dates et références.

L'application propose trois modes de traitement :

- **Résumé uniquement** : produit un résumé extractif de l'e-mail.
- **Traduction uniquement** : traduit l'e-mail dans la langue souhaitée.
- **Résumé + traduction** : génère d'abord un résumé, puis le traduit.

## ✨ Fonctionnalités

### 1. Résumé extractif bilingue

Le résumé repose sur une approche **TextRank**, enrichie par des caractéristiques métier.

Le traitement comprend :

1. Extraction de l'objet de l'e-mail.
2. Normalisation du texte.
3. Segmentation du contenu en phrases.
4. Suppression des mots vides (*stopwords*).
5. Vectorisation TF-IDF des phrases.
6. Calcul des similarités cosinus.
7. Construction d'un graphe de similarité.
8. Classement des phrases avec PageRank.
9. Calcul d'un score métier pour identifier les informations importantes.
10. Sélection des phrases pertinentes en limitant les redondances.

Le système prend notamment en compte :

- Les dates et échéances.
- Les montants financiers.
- Les pourcentages.
- Les références.
- Les quantités.
- Les actions à réaliser.
- Les décisions.

Le résumé conserve les phrases originales de l'e-mail afin de limiter les risques de déformation du contenu.

### 2. Traduction français / anglais

La traduction utilise les modèles préentraînés OPUS-MT :

| Direction | Modèle |
|---|---|
| Français → Anglais | `Helsinki-NLP/opus-mt-fr-en` |
| Anglais → Français | `Helsinki-NLP/opus-mt-en-fr` |

Le traitement comprend :

- Le découpage du texte en phrases.
- La traduction par lots (*batch processing*).
- La conservation de l'ordre des phrases.
- La reconstruction du texte en préservant sa structure.

Les modèles sont chargés uniquement lorsqu'ils sont nécessaires, puis conservés en mémoire.

### 3. Interface utilisateur

L'interface est développée avec Streamlit.

Elle permet de :

- Saisir ou coller le contenu d'un e-mail.
- Sélectionner la langue source.
- Sélectionner la langue cible.
- Choisir le type de traitement.
- Afficher le résumé et/ou la traduction.
- Consulter le temps de traitement.

## 🛠️ Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| Streamlit | Interface web |
| PyTorch | Exécution des modèles de traduction |
| Transformers | Chargement et utilisation des modèles OPUS-MT |
| OPUS-MT | Traduction français / anglais |
| NLTK | Segmentation des phrases et stopwords |
| Scikit-learn | Vectorisation TF-IDF et similarité cosinus |
| NetworkX | Construction du graphe et PageRank |
| NumPy | Manipulation des matrices et calculs numériques |

## 🏗️ Architecture du projet

```text
MailSummarizer/
├── app.py
├── requirements.txt
├── README.md
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── summarizer.py
│   │   ├── textrank.py
│   │   └── translator.py
│   └── services/
│       ├── __init__.py
│       └── email_service.py
└── tests/
    ├── __init__.py
    ├── test_critical_features.py
    ├── test_decision_changes.py
    ├── test_decision_variations.py
    ├── test_email_service.py
    ├── test_multiple_actions.py
    ├── test_preprocessing.py
    ├── test_same_responsible.py
    ├── test_summarizer_manual.py
    └── test_valid_date_comparison.py
```

### Rôle des principaux fichiers

#### `app.py`

Point d'entrée de l'application Streamlit.

Il gère l'interface utilisateur, les paramètres de traitement, l'affichage des résultats et la mise en cache des composants.

#### `src/models/textrank.py`

Implémente le moteur de résumé extractif bilingue basé sur TextRank, TF-IDF, la similarité cosinus et PageRank.

Il intègre également des règles de détection des informations métier.

#### `src/models/translator.py`

Contient la classe `EmailTranslator`, responsable de la traduction français / anglais à l'aide des modèles OPUS-MT.

Il gère le chargement des modèles, le traitement par lots et la reconstruction du texte traduit.

#### `src/models/summarizer.py`

Contient une ancienne implémentation de résumé abstractive basée sur mT5. Ce composant est conservé dans le projet, mais n'est pas utilisé par l'application actuelle.

#### `src/services/email_service.py`

Contient la classe `EmailService`, qui centralise la logique métier et orchestre les traitements.

Elle est indépendante de Streamlit et prend en charge les trois opérations :

- `Operation.SUMMARY`
- `Operation.TRANSLATION`
- `Operation.BOTH`

#### `tests/`

Contient les tests unitaires et fonctionnels portant notamment sur :

- Le prétraitement des e-mails.
- La détection des informations critiques.
- Les changements de décisions et d'échéances.
- La gestion de plusieurs actions.
- La gestion de plusieurs responsables.
- La comparaison des dates.
- Le fonctionnement du service de traitement.

## ⚙️ Installation

### Prérequis

- Python 3.12 recommandé.
- pip.
- Git.

### 1. Cloner le projet

```bash
git clone <URL_DU_DEPOT>
cd MailSummarizer
```

### 2. Créer un environnement virtuel

Sous Linux ou WSL :

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Sous Windows :

```powershell
.venv\Scripts\activate
```

### 3. Installer les dépendances

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Télécharger les ressources NLTK

TextRank utilise les ressources linguistiques NLTK pour la segmentation des phrases et la suppression des mots vides.

```bash
python -m nltk.downloader stopwords punkt punkt_tab
```

## 🚀 Lancement de l'application

Depuis la racine du projet, avec l'environnement virtuel activé :

```bash
streamlit run app.py
```

L'application est accessible à l'adresse :

```text
http://localhost:8501
```

Au premier traitement nécessitant une traduction, les modèles OPUS-MT peuvent nécessiter un téléchargement.

Les modèles chargés sont ensuite conservés en mémoire grâce au mécanisme de cache de Streamlit.

## 🧪 Exécution des tests

Pour lancer l'ensemble des tests :

```bash
python -m unittest discover -s tests -v
```

Pour exécuter uniquement les tests du service :

```bash
python -m unittest tests.test_email_service -v
```

Pour vérifier la syntaxe des fichiers Python :

```bash
python -m compileall -q app.py src tests
```

## 🔄 Fonctionnement général

```text
                 Utilisateur
                      |
                      v
                Interface Streamlit
                    app.py
                      |
                      v
                  EmailService
                      |
          +-----------+-----------+
          |           |           |
          v           v           v
       Résumé     Traduction   Résumé +
       seul       seule        traduction
          |           |           |
          v           v           v
      TextRank     OPUS-MT      TextRank
          |           |           |
          |           |           v
          |           |        OPUS-MT
          |           |           |
          +-----------+-----------+
                      |
                      v
                Résultats affichés
```

## ⚡ Gestion des performances

Plusieurs mécanismes sont utilisés pour limiter les temps de traitement :

- **Chargement paresseux** : les modèles ne sont chargés que lorsqu'une opération en a besoin.
- **Cache Streamlit** : les instances des composants sont partagées entre les sessions.
- **Traduction par lots** : les phrases sont regroupées pour réduire les appels au modèle.
- **Inférence PyTorch** : utilisation de `torch.inference_mode()` pendant la génération.
- **Gestion du chargement concurrent** : verrouillage du chargement des modèles de traduction.

L'application peut fonctionner sur CPU. Un GPU compatible CUDA peut accélérer l'exécution des modèles de traduction.

## ⚠️ Limites connues

- Le résumé est extractif : les phrases sélectionnées sont issues du texte original et ne sont pas reformulées.
- La qualité du résumé dépend de la segmentation, des scores de pertinence et des règles de détection métier.
- La détection des dates, références, décisions et échéances repose notamment sur des expressions régulières ; certains cas particuliers peuvent ne pas être reconnus correctement.
- La traduction automatique peut introduire des erreurs, notamment pour les formulations métier ou les termes très spécialisés.
- Les modèles de traduction nécessitent une connexion Internet lors de leur premier téléchargement.

## 📌 Évolutions possibles

- Améliorer la détection des échéances et des décisions contradictoires.
- Renforcer la conservation des informations critiques dans les résumés.
- Évaluer quantitativement la qualité des résumés français et anglais.
- Comparer les résultats de TextRank avec d'autres approches de résumé automatique.
- Ajouter la prise en charge d'autres langues.
- Améliorer l'interface utilisateur et l'expérience de traitement.

## 👨‍💻 Auteur

Projet développé dans le cadre d'un travail de développement et d'expérimentation autour du traitement automatique du langage naturel (TALN), du résumé automatique et de la traduction neuronale.
