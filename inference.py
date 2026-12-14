import os
import joblib
import numpy as np
import pandas as pd

import streamlit as st
from sentence_transformers import SentenceTransformer


def build_text(template: str, mot1: str, mot2: str, connector: str, include_connector: bool) -> str:
    """
    Reproduit le format d'entraînement.

    - Ton training utilisait: "mot1: {m1} ; mot2: {m2}"
    - Ici on peut (option) injecter le connecteur dans mot2 ou dans un champ séparé.
    """
    # Uniformiser l’apostrophe si l’utilisateur choisit D’
    connector_norm = connector.replace("’", "'")

    # Option 1 (simple): coller le connecteur au mot2
    if include_connector:
        m2 = f"{connector_norm} {mot2}"

    # Template basé sur artifact, fallback si absent
    if template and "{m1}" in template and "{m2}" in template:
        return template.format(m1=mot1, m2=m2)

    # fallback robuste
    return f"mot1: {mot1} ; mot2: {m2}"


@st.cache_resource(show_spinner=False)
def load_artifacts(artifacts_dir: str):
    """
    Charge SentenceTransformer + classifier + label encoder + template
    et met en cache (Streamlit) pour éviter de recharger à chaque interaction.
    """
    if not os.path.isdir(artifacts_dir):
        raise FileNotFoundError(f"Dossier introuvable: {artifacts_dir}")

    clf_path = os.path.join(artifacts_dir, "classifier.joblib")
    le_path = os.path.join(artifacts_dir, "label_encoder.joblib")
    st_path = os.path.join(artifacts_dir, "sentence_transformer")
    tpl_path = os.path.join(artifacts_dir, "pair_template.txt")

    for p in [clf_path, le_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Artifact manquant: {p}")

    clf = joblib.load(clf_path)
    le = joblib.load(le_path)

    # Use local weights when available. Clean GitHub clones download the
    # large base model from Hugging Face on first use.
    has_local_weights = any(
        os.path.isfile(os.path.join(st_path, filename))
        for filename in ("model.safetensors", "pytorch_model.bin")
    )
    model_source = st_path if has_local_weights else os.getenv(
        "SENTENCE_TRANSFORMER_MODEL", "Lajavaness/sentence-camembert-large"
    )
    model = SentenceTransformer(model_source, tokenizer_kwargs={"use_fast": False})

    template = None
    if os.path.exists(tpl_path):
        with open(tpl_path, "r", encoding="utf-8") as f:
            template = f.read().strip()

    return model, clf, le, template


def _embed(model: SentenceTransformer, text: str) -> np.ndarray:
    emb = model.encode([text], normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(emb)


def predict_relation(model, clf, le, template, mot1: str, mot2: str, connector: str, include_connector: bool):
    text = build_text(template, mot1, mot2, connector, include_connector)
    x = _embed(model, text)

    pred_id = int(clf.predict(x)[0])
    pred_label = le.inverse_transform([pred_id])[0]

    conf = None
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(x)[0]
        conf = float(np.max(proba))

    return pred_label, conf, text


def top_k_relations(model, clf, le, template, mot1: str, mot2: str, connector: str, include_connector: bool, k: int = 5):
    text = build_text(template, mot1, mot2, connector, include_connector)
    x = _embed(model, text)

    if not hasattr(clf, "predict_proba"):
        # fallback: si pas de proba, on retourne seulement la prédiction
        pred_id = int(clf.predict(x)[0])
        pred_label = le.inverse_transform([pred_id])[0]
        return pd.DataFrame([{"relation": pred_label, "proba": np.nan}])

    proba = clf.predict_proba(x)[0]
    idx = np.argsort(proba)[::-1][:k]

    labels = le.inverse_transform(idx)
    probs = proba[idx]

    return pd.DataFrame({
        "relation": labels,
        "proba": probs.astype(float)
    })
