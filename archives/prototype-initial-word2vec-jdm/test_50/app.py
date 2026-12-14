import os
import json
import time
import sqlite3
import requests
import numpy as np
import streamlit as st
from urllib.parse import quote

# =========================
# CONFIG (must match training)
# =========================
JDM_URL = "https://jdm-api.demo.lirmm.fr/v0/"
CACHE_DB = "jdm_cache.sqlite"

RELATION_ID_MAP = {
    "r_depict": 172,
    "r_has_causitif": 42,
    "r_has_property": 153,
    "r_holo": 10,
    "r_lieu_origine": 15,
    "r_object_matière": 50,
    "r_own-1": 122,
    "r_processusagent": 137,
    "r_processusinstr-1": 80,
    "r_processuspatient": 138,
    "r_product_of": 54,
    "r_quantificateur": 174,
    "r_social_tie": 113,
    "r_topic": 142,
}

R_ISA_ID = 6
HASH_DIM = 512
TOP_K_ISA = 10

SLEEP_BETWEEN_RETRIES = 1
MAX_RETRIES = 5
TIMEOUT_SECONDS = 1

MODEL_PROTOS_PATH = "model_prototypes.npy"
MODEL_LABELS_PATH = "model_labels.json"

# =========================
# API ERROR DETECTION
# =========================
def is_jdm_error(payload) -> bool:
    if payload is None or not isinstance(payload, dict):
        return True
    if payload.get("_error") is True:
        return True
    if "error" in payload and payload["error"]:
        return True
    if "message" in payload and isinstance(payload["message"], str) and "error" in payload["message"].lower():
        return True

    has_container = any(
        k in payload and isinstance(payload[k], list)
        for k in ["relations", "data", "edges", "result"]
    )
    if not has_container and not isinstance(payload.get("relation"), dict):
        return True
    return False

# =========================
# CACHE SQLITE
# =========================
class SqliteCache:
    def __init__(self, path=CACHE_DB):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self._init_db()

    def _init_db(self):
        cur = self.conn.cursor()
        cur.execute(
            "CREATE TABLE IF NOT EXISTS cache ("
            "k TEXT PRIMARY KEY, "
            "v TEXT NOT NULL, "
            "created_at INTEGER NOT NULL)"
        )
        self.conn.commit()

    def get(self, key: str):
        cur = self.conn.cursor()
        cur.execute("SELECT v FROM cache WHERE k=?", (key,))
        row = cur.fetchone()
        if row is None:
            return None
        return json.loads(row[0])

    def set(self, key: str, value):
        cur = self.conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO cache(k, v, created_at) VALUES(?,?,?)",
            (key, json.dumps(value, ensure_ascii=False), int(time.time()))
        )
        self.conn.commit()

# =========================
# JDM CLIENT
# =========================
class JDMClient:
    def __init__(self, cache: SqliteCache, timeout=TIMEOUT_SECONDS, max_retries=MAX_RETRIES):
        self.cache = cache
        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()

    @staticmethod
    def _enc(term: str) -> str:
        return quote(term, safe="")

    def _get_json(self, url: str, cache_key: str):
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached

        for attempt in range(self.max_retries):
            try:
                r = self.session.get(url, timeout=self.timeout)
                r.raise_for_status()
                data = r.json()
                if is_jdm_error(data):
                    raise ValueError("JDM payload indicates error/unexpected format")
                self.cache.set(cache_key, data)
                return data
            except Exception as e:
                if attempt == self.max_retries - 1:
                    data = {"_error": True, "_url": url, "_msg": str(e)}
                    self.cache.set(cache_key, data)
                    return data
                time.sleep(SLEEP_BETWEEN_RETRIES)

    def relation_from_to(self, node1: str, relation_id: int, node2: str):
        n1 = self._enc(node1)
        n2 = self._enc(node2)
        url = f"{JDM_URL}relations/from/{n1}/to/{n2}?types_ids={relation_id}"
        key = f"from_to|{node1}|{relation_id}|{node2}"
        return self._get_json(url, key)

    def relations_from(self, node: str, relation_id: int, min_weight: int = 1):
        n = self._enc(node)
        url = f"{JDM_URL}relations/from/{n}?types_ids={relation_id}&min_weight={min_weight}"
        key = f"from|{node}|{relation_id}|minw={min_weight}"
        return self._get_json(url, key)

# =========================
# FEATURE EXTRACTION
# =========================
def extract_max_weight_from_to(resp_json) -> float:
    if not isinstance(resp_json, dict) or resp_json.get("_error"):
        return 0.0

    candidates = []
    for k in ["relations", "data", "edges", "result"]:
        if k in resp_json and isinstance(resp_json[k], list):
            candidates = resp_json[k]
            break

    if not candidates and isinstance(resp_json.get("relation"), dict):
        candidates = [resp_json["relation"]]

    best = 0.0
    for it in candidates:
        if not isinstance(it, dict):
            continue
        w = None
        for wk in ["w", "weight", "poids", "score"]:
            if wk in it:
                w = it[wk]
                break
        if w is None:
            continue
        try:
            w = float(w)
        except Exception:
            continue
        if w > best:
            best = w
    return best

def extract_isa_types(resp_json, top_k=TOP_K_ISA):
    if not isinstance(resp_json, dict) or resp_json.get("_error"):
        return []

    items = []
    for k in ["relations", "data", "edges", "result"]:
        if k in resp_json and isinstance(resp_json[k], list):
            items = resp_json[k]
            break

    pairs = []
    for it in items:
        if not isinstance(it, dict):
            continue

        target = None
        for tk in ["node2", "target", "to", "name2", "label2", "term2"]:
            if tk in it:
                target = it[tk]
                break
        if isinstance(target, dict):
            for nk in ["name", "label", "term"]:
                if nk in target:
                    target = target[nk]
                    break

        w = None
        for wk in ["w", "weight", "poids", "score"]:
            if wk in it:
                w = it[wk]
                break

        if target is None or w is None:
            continue

        try:
            w = float(w)
        except Exception:
            continue
        if w <= 0:
            continue

        pairs.append((str(target), w))

    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]

def stable_hash(text: str) -> int:
    h = 2166136261
    for ch in text:
        h ^= ord(ch)
        h = (h * 16777619) & 0xFFFFFFFF
    return h

# =========================
# VECTOR BUILDER
# =========================
class VectorBuilder:
    def __init__(self, jdm: JDMClient):
        self.jdm = jdm
        self.rel_names = list(RELATION_ID_MAP.keys())

    @property
    def dim(self):
        return 2 * len(self.rel_names) + HASH_DIM + 3

    def build_vector(self, A: str, B: str) -> np.ndarray:
        # BLOC 1
        bloc1 = []
        for rname in self.rel_names:
            rid = RELATION_ID_MAP[rname]
            resp = self.jdm.relation_from_to(A, rid, B)
            w = extract_max_weight_from_to(resp)
            exists = 1.0 if w > 0 else 0.0
            bloc1.extend([exists, w])
        bloc1 = np.array(bloc1, dtype=np.float32)

        # BLOC 2
        bloc2 = np.zeros((HASH_DIM,), dtype=np.float32)
        isa_resp = self.jdm.relations_from(B, R_ISA_ID, min_weight=1)
        isa_pairs = extract_isa_types(isa_resp, top_k=TOP_K_ISA)
        for term, w in isa_pairs:
            idx = stable_hash(term.lower()) % HASH_DIM
            bloc2[idx] += float(w)

        # BLOC 3
        if len(isa_pairs) == 0:
            isa_count, isa_max, isa_mean = 0.0, 0.0, 0.0
        else:
            ws = np.array([p[1] for p in isa_pairs], dtype=np.float32)
            isa_count = float(len(ws))
            isa_max = float(ws.max())
            isa_mean = float(ws.mean())
        bloc3 = np.array([isa_count, isa_max, isa_mean], dtype=np.float32)

        return np.concatenate([bloc1, bloc2, bloc3], axis=0)

# =========================
# MODEL (Prototype Classifier)
# =========================
def l2_normalize_rows(X: np.ndarray, eps=1e-12) -> np.ndarray:
    n = np.sqrt((X * X).sum(axis=1, keepdims=True)) + eps
    return X / n

class PrototypeClassifier:
    def __init__(self):
        self.protos = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xn = l2_normalize_rows(X.astype(np.float32))
        scores = Xn @ self.protos.T
        return scores.argmax(axis=1)

    def predict_scores(self, X: np.ndarray) -> np.ndarray:
        Xn = l2_normalize_rows(X.astype(np.float32))
        return Xn @ self.protos.T  # cosine similarities

# =========================
# LOADING
# =========================
@st.cache_resource
def load_artifacts():
    if not os.path.exists(MODEL_PROTOS_PATH) or not os.path.exists(MODEL_LABELS_PATH):
        raise FileNotFoundError(
            "Missing model files. Run training first to create "
            f"{MODEL_PROTOS_PATH} and {MODEL_LABELS_PATH}."
        )

    protos = np.load(MODEL_PROTOS_PATH)
    with open(MODEL_LABELS_PATH, "r", encoding="utf-8") as f:
        id2label_raw = json.load(f)
    id2label = {int(k): v for k, v in id2label_raw.items()}

    cache = SqliteCache(CACHE_DB)
    jdm = JDMClient(cache)
    vb = VectorBuilder(jdm)

    clf = PrototypeClassifier()
    clf.protos = protos

    return clf, vb, id2label

# =========================
# STREAMLIT UI
# =========================
st.set_page_config(page_title="JDM Relation Predictor (Prototype)", layout="centered")
st.title("JDM Relation Predictor (Experimental)")
st.caption("Enter two words (mot1, mot2). The app queries JDM, builds features, and predicts the relation.")

try:
    clf, vb, id2label = load_artifacts()
except Exception as e:
    st.error(str(e))
    st.stop()

col1, col2 = st.columns(2)
with col1:
    mot1 = st.text_input("mot1 (A)", value="chat")
with col2:
    mot2 = st.text_input("mot2 (B)", value="animal")

topn = st.slider("Show top-N predicted relations", min_value=3, max_value=15, value=5)

if st.button("Predict"):
    if not mot1.strip() or not mot2.strip():
        st.warning("Please enter both mot1 and mot2.")
        st.stop()

    with st.spinner("Querying JDM + building vector..."):
        x = vb.build_vector(mot1.strip(), mot2.strip()).reshape(1, -1)

    if x.shape[1] != clf.protos.shape[1]:
        st.error(
            f"Vector dim mismatch: built={x.shape[1]} vs model={clf.protos.shape[1]}. "
            "Make sure the Streamlit config matches training config."
        )
        st.stop()

    scores = clf.predict_scores(x).ravel()
    pred_id = int(scores.argmax())
    pred_label = id2label.get(pred_id, str(pred_id))

    st.success(f"Predicted relation: **{pred_label}**")

    # Top-N table
    top_idx = np.argsort(scores)[::-1][:topn]
    rows = []
    for i in top_idx:
        rows.append({"class_id": int(i), "relation": id2label.get(int(i), str(i)), "score": float(scores[i])})

    st.subheader("Top scores (cosine similarity)")
    st.dataframe(rows, use_container_width=True)

    # Quick debug: show feature dimension
    st.caption(f"Vector dim = {vb.dim} | Prototypes dim = {clf.protos.shape[1]}")

