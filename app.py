import streamlit as st
import pandas as pd

from inference import load_artifacts, predict_relation, top_k_relations

st.set_page_config(
    page_title="Prédiction de relation (mot1 ↔ mot2)",
    page_icon="🔎",
    layout="centered"
)

st.title("🔎 Prédiction de relation entre deux mots")
st.caption("Entrer deux mots, choisir le connecteur (De la / D’ / D'un / D'une / Du), puis lancer la prédiction.")

# --- UI ---
with st.sidebar:
    st.header("⚙️ Configuration")
    artifacts_dir = st.text_input("Dossier des artifacts", value="artifacts_relation_model")
    include_connector = st.checkbox("Inclure le connecteur dans le texte d'inférence", value=False)
    topk = st.slider("Top-K à afficher", min_value=3, max_value=10, value=5, step=1)

mot1 = st.text_input("Mot 1", value="", placeholder="ex: élégance")
connector = st.selectbox("Connecteur", ["De","De la", "D’", "D'un", "D'une", "Du"])
mot2 = st.text_input("Mot 2", value="", placeholder="ex: mannequin")

col1, col2 = st.columns([1, 1])
with col1:
    do_predict = st.button("🚀 Prédire", type="primary", use_container_width=True)
with col2:
    st.button("🧹 Effacer", use_container_width=True, on_click=lambda: None)

# --- Load model once ---
try:
    model, clf, le, template = load_artifacts(artifacts_dir)
except Exception as e:
    st.error("Impossible de charger les artifacts. Vérifie le chemin et le contenu du dossier.")
    st.exception(e)
    st.stop()

# --- Prediction ---
if do_predict:
    if not mot1.strip() or not mot2.strip():
        st.warning("Merci de remplir Mot 1 et Mot 2.")
        st.stop()

    # Normalisation légère
    m1 = mot1.strip()
    m2 = mot2.strip()

    pred_label, conf, used_text = predict_relation(
        model=model,
        clf=clf,
        le=le,
        template=template,
        mot1=m1,
        mot2=m2,
        connector=connector,
        include_connector=include_connector
    )

    st.subheader("✅ Résultat")
    st.write(f"**Relation prédite :** `{pred_label}`")
    if conf is not None:
        st.write(f"**Confiance :** `{conf:.3f}`")

    with st.expander("Voir le texte exact envoyé au modèle"):
        st.code(used_text)

    # Top-K
    st.subheader(f"📌 Top {topk} relations")
    top_df = top_k_relations(
        model=model,
        clf=clf,
        le=le,
        template=template,
        mot1=m1,
        mot2=m2,
        connector=connector,
        include_connector=include_connector,
        k=topk
    )
    st.dataframe(top_df, use_container_width=True, hide_index=True)

    # Petit graphique
    st.bar_chart(top_df.set_index("relation")["proba"])
