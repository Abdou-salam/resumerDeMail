import time

import streamlit as st

from src.models.extractive import ExtractiveSummarizer
from src.models.translator import EmailTranslator
from src.services.email_service import EmailService, Operation

LANGUAGES = {"Français": "fr", "Anglais": "en"}
OPERATIONS = {
    "Résumé uniquement": Operation.SUMMARY,
    "Traduction uniquement": Operation.TRANSLATION,
    "Résumé + traduction": Operation.BOTH,
}

st.set_page_config(page_title="MailSummarizer", page_icon="📧", layout="wide")


# Chargement paresseux : ces fonctions ne sont exécutées que lorsque le
# service a besoin du modèle, puis le résultat est mis en cache et partagé
# entre les sessions. L'interface s'affiche donc immédiatement.
@st.cache_resource(show_spinner="Chargement du modèle de résumé...")
def get_summarizer() -> ExtractiveSummarizer:
    return ExtractiveSummarizer(max_sentences=3)


@st.cache_resource(show_spinner="Chargement du modèle de traduction...")
def get_translator() -> EmailTranslator:
    return EmailTranslator()


def get_service() -> EmailService:
    # Construction quasi gratuite : aucun modèle n'est chargé ici.
    return EmailService(get_summarizer, get_translator)


def show(text: str) -> None:
    # Markdown ignore les retours à la ligne simples
    st.write(text.replace("\n", "  \n"))


def main():
    st.title("📧 MailSummarizer")
    st.caption("Assistant de résumé et de traduction d'e-mails")
    st.divider()

    email = st.text_area(
        "Contenu de l'e-mail",
        placeholder="Collez votre e-mail ici...",
        height=250,
    )

    col1, col2 = st.columns(2)
    source_label = col1.selectbox("Langue de l'e-mail", list(LANGUAGES), index=0)
    target_label = col2.selectbox("Langue du résultat", list(LANGUAGES), index=1)
    operation_label = st.radio("Opération", list(OPERATIONS), horizontal=True)

    clicked = st.button("Traiter l'e-mail", type="primary")
    st.caption(
        "Le premier traitement est plus long : les modèles sont chargés "
        "à la demande, puis conservés en mémoire."
    )

    if not clicked:
        return

    if not email.strip():
        st.warning("Veuillez saisir un e-mail.")
        return

    operation = OPERATIONS[operation_label]

    if operation is not Operation.SUMMARY and source_label == target_label:
        st.warning(
            "La langue de l'e-mail et la langue du résultat sont identiques : "
            "choisissez des langues différentes pour traduire."
        )
        return

    try:
        with st.spinner("Analyse de votre e-mail..."):
            start = time.perf_counter()
            result = get_service().process(
                text=email,
                source=LANGUAGES[source_label],
                target=LANGUAGES[target_label],
                operation=operation,
            )
            elapsed = time.perf_counter() - start
    except Exception as error:
        st.error(f"Une erreur est survenue : {error}")
        return

    st.caption(f"Traité en {elapsed:.1f} s")

    if result.summary:
        st.subheader("📝 Résumé")
        show(result.summary)

    if result.translation:
        st.subheader("🌍 Traduction")
        show(result.translation)


if __name__ == "__main__":
    main()