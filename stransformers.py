# pip install -U sentence-transformers scikit-learn pandas numpy

import re
import pandas as pd
import numpy as np
import os
import joblib

from sentence_transformers import SentenceTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report, accuracy_score

DATA_PATH = "dataset_global.csv"
OUT_DIR = "artifacts_relation_model"
os.makedirs(OUT_DIR, exist_ok=True)

# ----------------------------
# 1) Charger + nettoyage
# ----------------------------
df = pd.read_csv(DATA_PATH)

# Normaliser noms de colonnes au cas où
df.columns = [c.strip().lower() for c in df.columns]

required = {"mot1", "mot2", "relation"}
missing = required - set(df.columns)
if missing:
    raise ValueError(f"Colonnes manquantes: {missing}. Colonnes trouvées: {df.columns.tolist()}")

# Nettoyage basique
for c in ["mot1", "mot2", "relation"]:
    df[c] = df[c].astype(str).str.strip()

# Heuristique si "mot2" contient une relation collée (ex: "mannequin r_has_property")
# -> on sépare si on détecte un motif r_xxx
rel_pattern = re.compile(r"\s+(r_.*)$", re.IGNORECASE)

def split_mot2_relation(row):
    mot2 = row["mot2"]
    rel = row["relation"]
    m = rel_pattern.search(mot2)
    if m:
        rel_from_mot2 = m.group(1)
        mot2_clean = rel_pattern.sub("", mot2).strip()
        # Si relation vide ou incohérente, on remplace
        if not rel or rel.lower() in {"nan", "none", ""}:
            rel = rel_from_mot2
        # Si relation présente mais mot2 la contient aussi, on garde relation colonne et on nettoie mot2
        return mot2_clean, rel
    return mot2, rel

df[["mot2", "relation"]] = df.apply(
    lambda r: pd.Series(split_mot2_relation(r)),
    axis=1
)

# Filtrer lignes invalides
df = df[(df["mot1"] != "") & (df["mot2"] != "") & (df["relation"] != "")]
df = df.dropna(subset=["mot1", "mot2", "relation"]).reset_index(drop=True)

print("Aperçu:")
print(df.head())
print("\nNb lignes:", len(df))
print("Nb relations uniques:", df["relation"].nunique())

# Optionnel: si très rares classes (ex: 1 seul exemple) -> compliquent le split stratifié
# Ici on garde tout, mais tu peux filtrer les relations trop rares:
# min_count = 3
# counts = df["relation"].value_counts()
# df = df[df["relation"].isin(counts[counts >= min_count].index)].reset_index(drop=True)

# ----------------------------
# 2) Encoder labels (beaucoup de classes)
# ----------------------------
le = LabelEncoder()
y = le.fit_transform(df["relation"].values)

# Split stratifié (si certaines classes ont 1 seul exemple, ça peut échouer)
try:
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        df[["mot1", "mot2"]], y, test_size=0.2, random_state=42, stratify=y
    )
except ValueError:
    # fallback sans stratify si trop de classes ultra rares
    X_train_df, X_test_df, y_train, y_test = train_test_split(
        df[["mot1", "mot2"]], y, test_size=0.2, random_state=42
    )

# ----------------------------
# 3) Modèle Sentence Transformer FR
# ----------------------------
# Bon choix FR:
# - "dangvantuan/sentence-camembert-large"
# Alternative multi-lingue très solide:
# - "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
model = SentenceTransformer(
    "Lajavaness/sentence-camembert-large",
    tokenizer_kwargs={"use_fast": False},
)
# Fonction pour générer embeddings en batch
def embed_texts(texts, batch_size=256, normalize=True):
    return model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=normalize
    )

# Construire une phrase de contexte pour chaque paire (améliore souvent vs mot seul)
# Tu peux tester plusieurs templates.
def pair_to_text(m1, m2):
    return f"mot1: {m1} ; mot2: {m2}"

train_pairs = [pair_to_text(a, b) for a, b in zip(X_train_df["mot1"], X_train_df["mot2"])]
test_pairs  = [pair_to_text(a, b) for a, b in zip(X_test_df["mot1"], X_test_df["mot2"])]

E_train = embed_texts(train_pairs, batch_size=256, normalize=True)
E_test  = embed_texts(test_pairs, batch_size=256, normalize=True)

# ----------------------------
# 4) Features de relation (option A: uniquement embedding de la paire)
# ----------------------------
X_train = E_train
X_test = E_test

# ---- Option B (souvent mieux): combiner embeddings séparés ----
# Si tu veux tester:
# e1_train = embed_texts(X_train_df["mot1"].tolist(), batch_size=256, normalize=True)
# e2_train = embed_texts(X_train_df["mot2"].tolist(), batch_size=256, normalize=True)
# X_train = np.hstack([e1_train, e2_train, np.abs(e1_train - e2_train), e1_train * e2_train])
#
# e1_test = embed_texts(X_test_df["mot1"].tolist(), batch_size=256, normalize=True)
# e2_test = embed_texts(X_test_df["mot2"].tolist(), batch_size=256, normalize=True)
# X_test = np.hstack([e1_test, e2_test, np.abs(e1_test - e2_test), e1_test * e2_test])

print("Shape X_train:", X_train.shape, "Shape X_test:", X_test.shape)

# ----------------------------
# 5) Classifieur multi-classes scalable (beaucoup de relations)
# ----------------------------
# SGDClassifier est très bon sur gros volumes (linéaire, rapide, supporte beaucoup de classes)
clf = SGDClassifier(
    loss="log_loss",       # logistic regression (softmax via OvR/Multinomial selon impl)
    alpha=1e-5,
    max_iter=2000,
    tol=1e-3,
    n_jobs=-1,
    random_state=42
)

clf.fit(X_train, y_train)
pred = clf.predict(X_test)

acc = accuracy_score(y_test, pred)
print("\nAccuracy:", acc)

# Rapport détaillé (attention: long si énormément de classes)
print("\nClassification report (macro/weighted):")
print(classification_report(y_test, pred, target_names=le.classes_, zero_division=0))
# ----------------------------
# Cache embeddings par mot (utile si beaucoup de répétitions)
# ----------------------------
all_words = pd.concat([df["mot1"], df["mot2"]]).unique().tolist()

word_emb = model.encode(all_words, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
word_to_vec = {w: v for w, v in zip(all_words, word_emb)}

joblib.dump(word_to_vec, os.path.join(OUT_DIR, "word_embeddings.joblib"))
print(f"✅ Saved {len(word_to_vec)} word embeddings")

# ----------------------------
# 6) Prédire sur un exemple
# ----------------------------
def predict_relation(m1, m2):
    t = pair_to_text(m1, m2)
    e = embed_texts([t], batch_size=32, normalize=True)
    p = clf.predict(e)[0]
    proba = None
    if hasattr(clf, "predict_proba"):
        proba = float(np.max(clf.predict_proba(e)))
    return le.inverse_transform([p])[0], proba

rel, conf = predict_relation("élégance", "mannequin")
print("\nExemple prédiction:", rel, "confiance:", conf)
# ----------------------------
# 7) Sauvegarde pour deployment
# ----------------------------
# 1) Sauver le classifieur + l'encodeur de labels
joblib.dump(clf, os.path.join(OUT_DIR, "classifier.joblib"))
joblib.dump(le,  os.path.join(OUT_DIR, "label_encoder.joblib"))

# 2) Sauver le SentenceTransformer (poids + config)
model.save(os.path.join(OUT_DIR, "sentence_transformer"))

# 3) Sauver aussi le template (important pour reproduire l'inférence)
with open(os.path.join(OUT_DIR, "pair_template.txt"), "w", encoding="utf-8") as f:
    f.write("mot1: {m1} ; mot2: {m2}\n")

print(f"✅ Artifacts saved to: {OUT_DIR}")
