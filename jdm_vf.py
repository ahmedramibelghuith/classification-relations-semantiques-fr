import os
import csv
import json
import time
import sqlite3
import argparse
from typing import Dict, List, Tuple

import numpy as np
import requests
from urllib.parse import quote

# =========================
# CONFIG (defaults)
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

SEED = 42
TIMEOUT_SECONDS = 3
MAX_RETRIES = 5
SLEEP_BETWEEN_RETRIES = 2

# Disk artifacts (resumable)
ART_DIR = "artifacts"
SPLITS_JSON = os.path.join(ART_DIR, "splits.json")

X_TRAIN_PATH = os.path.join(ART_DIR, "X_train.npy")
Y_TRAIN_REL_PATH = os.path.join(ART_DIR, "y_train_rel.npy")
X_TEST_PATH = os.path.join(ART_DIR, "X_test.npy")
Y_TEST_REL_PATH = os.path.join(ART_DIR, "y_test_rel.npy")

CKPT_VEC_TRAIN = os.path.join(ART_DIR, "checkpoint_vec_train.json")
CKPT_VEC_TEST = os.path.join(ART_DIR, "checkpoint_vec_test.json")

MODELS_DIR = os.path.join(ART_DIR, "models")
LR_DIR = os.path.join(MODELS_DIR, "lr")
RF_DIR = os.path.join(MODELS_DIR, "rf")
CKPT_MODELS = os.path.join(ART_DIR, "checkpoint_models.json")

BAD_ROWS_CSV = os.path.join(ART_DIR, "bad_rows.csv")


# =========================
# UTILITIES
# =========================
def ensure_dirs():
    os.makedirs(ART_DIR, exist_ok=True)
    os.makedirs(LR_DIR, exist_ok=True)
    os.makedirs(RF_DIR, exist_ok=True)


def load_checkpoint(path: str) -> int:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return int(obj.get("next_index", 0))
    except FileNotFoundError:
        return 0
    except Exception:
        return 0


def save_checkpoint(path: str, next_index: int) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"next_index": int(next_index)}, f)


def append_bad_row(row: Tuple[str, str, str], reason: str) -> None:
    header = ["mot1", "mot2", "relation", "reason"]
    file_exists = os.path.exists(BAD_ROWS_CSV)
    with open(BAD_ROWS_CSV, "a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if not file_exists:
            w.writerow(header)
        w.writerow([row[0], row[1], row[2], reason])


def safe_filename(label: str) -> str:
    out = []
    for ch in label:
        if ch.isalnum() or ch in ("-", "_"):
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out)
    return s[:200] if len(s) > 200 else s


# =========================
# SQLITE CACHE
# =========================
class SqliteCache:
    def __init__(self, path=CACHE_DB):
        self.conn = sqlite3.connect(path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT NOT NULL, created_at INTEGER NOT NULL)"
        )
        self.conn.commit()

    def get(self, key: str):
        row = self.conn.execute("SELECT v FROM cache WHERE k=?", (key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def set(self, key: str, value):
        self.conn.execute(
            "INSERT OR REPLACE INTO cache(k,v,created_at) VALUES(?,?,?)",
            (key, json.dumps(value, ensure_ascii=False), int(time.time())),
        )
        self.conn.commit()


# =========================
# JDM CLIENT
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
    return False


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
                    raise ValueError("Bad payload")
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

    # IMPORTANT FIX: default min_weight=0 (not 1)
    def relations_from(self, node: str, relation_id: int, min_weight: int = 0):
        n = self._enc(node)
        url = f"{JDM_URL}relations/from/{n}?types_ids={relation_id}&min_weight={min_weight}"
        key = f"from|{node}|{relation_id}|minw={min_weight}"
        return self._get_json(url, key)


# =========================
# FEATURE EXTRACTION
# =========================
def _find_list_field(resp_json: dict):
    for k in ["relations", "data", "edges", "result"]:
        if k in resp_json and isinstance(resp_json[k], list):
            return resp_json[k]
    return []


def extract_max_weight_from_to(resp_json) -> float:
    if not isinstance(resp_json, dict) or resp_json.get("_error"):
        return 0.0

    candidates = _find_list_field(resp_json)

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
        best = max(best, w)
    return best


def extract_isa_types(resp_json, top_k=TOP_K_ISA):
    if not isinstance(resp_json, dict) or resp_json.get("_error"):
        return []

    items = _find_list_field(resp_json)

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
            target = target.get("name") or target.get("label") or target.get("term")

        w = it.get("w") or it.get("weight") or it.get("poids") or it.get("score")
        if target is None or w is None:
            continue

        try:
            w = float(w)
        except Exception:
            continue

        # Keep positive weights only (same behavior as your original)
        if w <= 0:
            continue

        pairs.append((str(target), w))

    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs[:top_k]


def stable_hash(text: str) -> int:
    # simple stable hash (FNV-1a)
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
        # BLOC 1: direct A->B
        bloc1 = []
        for rname in self.rel_names:
            rid = RELATION_ID_MAP[rname]
            resp = self.jdm.relation_from_to(A, rid, B)
            w = extract_max_weight_from_to(resp)
            exists = 1.0 if w > 0 else 0.0
            bloc1.extend([exists, w])
        bloc1 = np.array(bloc1, dtype=np.float32)

        # BLOC 2: ISA(B) hashed
        bloc2 = np.zeros((HASH_DIM,), dtype=np.float32)

        # IMPORTANT FIX: min_weight=0 (not 1)
        isa_resp = self.jdm.relations_from(B, R_ISA_ID, min_weight=0)

        isa_pairs = extract_isa_types(isa_resp, top_k=TOP_K_ISA)
        for term, w in isa_pairs:
            idx = stable_hash(term.lower()) % HASH_DIM
            bloc2[idx] += float(w)

        # BLOC 3: stats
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
# DATA LOADING + SPLIT
# =========================
def load_dataset_csv(path: str) -> List[Tuple[str, str, str]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        sample = f.read(2048)
        f.seek(0)
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        reader = csv.DictReader(f, dialect=dialect)
        for r in reader:
            a = (r.get("mot1") or "").strip()
            b = (r.get("mot2") or "").strip()
            rel = (r.get("relation") or r.get("label") or "").strip()
            if a and b and rel:
                rows.append((a, b, rel))
    return rows


def build_splits(rows: List[Tuple[str, str, str]], per_rel: int, test_ratio: float, seed: int):
    """
    TRAIN ON ALL DATA:
    - ignores per_rel cap (keeps ALL examples per relation)
    - keeps any relation with >=2 rows (minimum for train/test split)
    """
    rng = np.random.default_rng(seed)

    by_rel: Dict[str, List[Tuple[str, str, str]]] = {}
    for a, b, rel in rows:
        by_rel.setdefault(rel, []).append((a, b, rel))

    train_rows: List[Tuple[str, str, str]] = []
    test_rows: List[Tuple[str, str, str]] = []

    used_relations = []
    for rel, items in by_rel.items():
        items = items.copy()  # ALL DATA (no slicing)

        # need at least 2 to make train/test non-empty
        if len(items) < 2:
            continue

        rng.shuffle(items)

        # ensure both sets are non-empty
        n_test = max(1, int(round(test_ratio * len(items))))
        if n_test >= len(items):
            n_test = len(items) - 1

        test_rows.extend(items[:n_test])
        train_rows.extend(items[n_test:])
        used_relations.append(rel)

    rng.shuffle(train_rows)
    rng.shuffle(test_rows)
    used_relations = sorted(list(set(used_relations)))
    return train_rows, test_rows, used_relations


def save_splits(train_rows, test_rows, used_relations, meta: dict):
    obj = {
        "meta": meta,
        "relations": used_relations,
        "train_rows": train_rows,
        "test_rows": test_rows,
    }
    with open(SPLITS_JSON, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_splits():
    with open(SPLITS_JSON, "r", encoding="utf-8") as f:
        obj = json.load(f)
    return obj["train_rows"], obj["test_rows"], obj["relations"], obj.get("meta", {})


# =========================
# RESUMABLE VECTORIZATION
# =========================
def vectorize_resumable(
    rows_list: List[Tuple[str, str, str]],
    vb: VectorBuilder,
    X_path: str,
    y_path: str,
    ckpt_path: str,
    save_every: int = 25,
) -> Tuple[np.ndarray, np.ndarray]:
    N = len(rows_list)
    D = vb.dim
    start = load_checkpoint(ckpt_path)

    # allocate/load arrays
    if start > 0 and os.path.exists(X_path) and os.path.exists(y_path):
        try:
            X = np.load(X_path)
            y = np.load(y_path, allow_pickle=True)
            if X.shape != (N, D) or y.shape != (N,):
                raise ValueError("Shape mismatch -> restart")
        except Exception:
            X = np.zeros((N, D), dtype=np.float32)
            y = np.empty((N,), dtype=object)
            start = 0
    else:
        X = np.zeros((N, D), dtype=np.float32)
        y = np.empty((N,), dtype=object)
        start = 0

    print(f"[vectorize] resume at {start}/{N}")

    for i in range(start, N):
        A, B, rel = rows_list[i]
        try:
            vec = vb.build_vector(A, B)

            # Note: Do NOT drop rows here; just log them.
            if float(vec.sum()) == 0.0:
                append_bad_row((A, B, rel), "all_zero_vector")

            X[i] = vec
            y[i] = rel

        except Exception as e:
            append_bad_row((A, B, rel), f"vector_exception: {e}")
            # keep zeros, still store label so indexing aligns
            y[i] = rel

        if (i + 1) % save_every == 0:
            np.save(X_path, X)
            np.save(y_path, y, allow_pickle=True)
            save_checkpoint(ckpt_path, i + 1)
            print(f"[vectorize] saved {i+1}/{N}")

    np.save(X_path, X)
    np.save(y_path, y, allow_pickle=True)
    save_checkpoint(ckpt_path, N)
    print("[vectorize] complete")
    return X, y


# =========================
# PER-RELATION MODELS (resumable)
# =========================
def load_models_checkpoint() -> dict:
    if not os.path.exists(CKPT_MODELS):
        return {"done_lr": [], "done_rf": []}
    try:
        with open(CKPT_MODELS, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"done_lr": [], "done_rf": []}


def save_models_checkpoint(obj: dict) -> None:
    with open(CKPT_MODELS, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def train_models_per_relation_resumable(X_train: np.ndarray, y_train_rel: np.ndarray, relations: List[str], seed: int):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    import joblib

    ckpt = load_models_checkpoint()
    done_lr = set(ckpt.get("done_lr", []))
    done_rf = set(ckpt.get("done_rf", []))

    if X_train.shape[0] == 0:
        raise ValueError("X_train has 0 samples. Fix vectorization/cleaning.")

    # TRAIN LR MODELS
    print(f"[train] LogisticRegression per relation (resume: {len(done_lr)}/{len(relations)})")
    for idx, rel in enumerate(relations, 1):
        if rel in done_lr:
            continue

        y_bin = (y_train_rel == rel).astype(int)

        lr = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
            ]
        )
        lr.fit(X_train, y_bin)

        outpath = os.path.join(LR_DIR, safe_filename(rel) + ".joblib")
        joblib.dump(lr, outpath)

        done_lr.add(rel)
        ckpt["done_lr"] = sorted(done_lr)
        save_models_checkpoint(ckpt)
        print(f"[train][LR] {idx}/{len(relations)} saved -> {outpath}")

    # TRAIN RF MODELS
    print(f"[train] RandomForest per relation (resume: {len(done_rf)}/{len(relations)})")
    for idx, rel in enumerate(relations, 1):
        if rel in done_rf:
            continue

        y_bin = (y_train_rel == rel).astype(int)

        rf = RandomForestClassifier(
            n_estimators=400,
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample",
        )
        rf.fit(X_train, y_bin)

        outpath = os.path.join(RF_DIR, safe_filename(rel) + ".joblib")
        joblib.dump(rf, outpath)

        done_rf.add(rel)
        ckpt["done_rf"] = sorted(done_rf)
        save_models_checkpoint(ckpt)
        print(f"[train][RF] {idx}/{len(relations)} saved -> {outpath}")


def load_models(relations: List[str]):
    import joblib

    lr_models = {}
    rf_models = {}

    for rel in relations:
        lr_path = os.path.join(LR_DIR, safe_filename(rel) + ".joblib")
        rf_path = os.path.join(RF_DIR, safe_filename(rel) + ".joblib")
        if os.path.exists(lr_path):
            lr_models[rel] = joblib.load(lr_path)
        if os.path.exists(rf_path):
            rf_models[rel] = joblib.load(rf_path)

    return lr_models, rf_models


def predict_relation(models_dict: Dict[str, object], X: np.ndarray):
    rels = list(models_dict.keys())
    scores = np.zeros((X.shape[0], len(rels)), dtype=np.float32)

    for j, rel in enumerate(rels):
        clf = models_dict[rel]
        prob = clf.predict_proba(X)[:, 1]
        scores[:, j] = prob

    best_idx = scores.argmax(axis=1)
    pred_rels = np.array([rels[i] for i in best_idx], dtype=object)
    return pred_rels, scores


# =========================
# MAIN
# =========================
def main():
    ensure_dirs()

    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="dataset_global.csv", help="Path to dataset CSV")
    ap.add_argument(
        "--per_rel",
        type=int,
        default=100,
        help="(Ignored) Kept for backward compatibility. Script now uses ALL rows per relation.",
    )
    ap.add_argument("--test_ratio", type=float, default=0.2, help="Test ratio per relation")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--save_every", type=int, default=25, help="Save vectorization every N rows")
    args = ap.parse_args()

    # 1) Load or build splits (stable order across resume)
    if os.path.exists(SPLITS_JSON):
        train_rows, test_rows, relations, meta = load_splits()
        print("[splits] loaded from artifacts/splits.json")
        print("[splits] meta:", meta)
        print("[splits][NOTE] If you want to rebuild splits using the full dataset, delete artifacts/splits.json")
    else:
        print("[data] loading dataset...")
        rows = load_dataset_csv(args.csv)
        print("[data] total rows:", len(rows))

        train_rows, test_rows, relations = build_splits(
            rows, per_rel=args.per_rel, test_ratio=args.test_ratio, seed=args.seed
        )
        meta = {"csv": args.csv, "per_rel_ignored": True, "test_ratio": args.test_ratio, "seed": args.seed}
        save_splits(train_rows, test_rows, relations, meta)
        print("[splits] created and saved -> artifacts/splits.json")

    print(f"[splits] train={len(train_rows)} test={len(test_rows)} relations={len(relations)}")

    # 2) Init JDM + VectorBuilder
    cache = SqliteCache(CACHE_DB)
    jdm = JDMClient(cache)
    vb = VectorBuilder(jdm)
    print("[vector] dim =", vb.dim)

    # 3) Vectorize train/test (resumable)
    X_train, y_train_rel = vectorize_resumable(
        train_rows, vb, X_TRAIN_PATH, Y_TRAIN_REL_PATH, CKPT_VEC_TRAIN, save_every=args.save_every
    )
    X_test, y_test_rel = vectorize_resumable(
        test_rows, vb, X_TEST_PATH, Y_TEST_REL_PATH, CKPT_VEC_TEST, save_every=args.save_every
    )

    # 4) Cleaning step (never allow 0 samples)
    train_mask = (X_train.sum(axis=1) != 0)
    test_mask = (X_test.sum(axis=1) != 0)

    kept_train = int(train_mask.sum())
    kept_test = int(test_mask.sum())

    print(f"[clean] train kept {kept_train}/{X_train.shape[0]} | test kept {kept_test}/{X_test.shape[0]}")

    if kept_train == 0:
        print(
            "[clean][WARN] All training vectors are zero. Falling back to uncleaned training set "
            "(training will proceed, but performance may be poor)."
        )
        X_train2, y_train2 = X_train, y_train_rel
    else:
        X_train2, y_train2 = X_train[train_mask], y_train_rel[train_mask]

    if kept_test == 0:
        print("[clean][WARN] All test vectors are zero. Falling back to uncleaned test set.")
        X_test2, y_test2 = X_test, y_test_rel
    else:
        X_test2, y_test2 = X_test[test_mask], y_test_rel[test_mask]

    # Optional debug counts
    print("[debug] nonzero train vectors:", int((X_train2.sum(axis=1) != 0).sum()))
    print("[debug] nonzero test vectors :", int((X_test2.sum(axis=1) != 0).sum()))

    # 5) Train per-relation models (resumable)
    train_models_per_relation_resumable(X_train2, y_train2, relations, seed=args.seed)

    # 6) Load models + compare LR vs RF
    from sklearn.metrics import accuracy_score, f1_score

    lr_models, rf_models = load_models(relations)
    if len(lr_models) == 0 or len(rf_models) == 0:
        print("[models] ERROR: missing models. Check artifacts/models/ folders.")
        return

    y_pred_lr, _ = predict_relation(lr_models, X_test2)
    y_pred_rf, _ = predict_relation(rf_models, X_test2)

    acc_lr = accuracy_score(y_test2, y_pred_lr)
    f1_lr = f1_score(y_test2, y_pred_lr, average="macro")

    acc_rf = accuracy_score(y_test2, y_pred_rf)
    f1_rf = f1_score(y_test2, y_pred_rf, average="macro")

    print("\n=== OVERALL COMPARISON ===")
    print(f"LogReg-per-relation   acc={acc_lr:.4f}   f1_macro={f1_lr:.4f}")
    print(f"RF-per-relation       acc={acc_rf:.4f}   f1_macro={f1_rf:.4f}")

    print("\n=== SAMPLE (first 10) true -> LR / RF ===")
    for i in range(min(10, len(y_test2))):
        print("-", y_test2[i], "->", y_pred_lr[i], "/", y_pred_rf[i])

    print("\n=== PER-RELATION ACCURACY (on its own examples) ===")
    for rel in relations:
        mask = (y_test2 == rel)
        if mask.sum() == 0:
            continue
        acc_rel_lr = accuracy_score(y_test2[mask], y_pred_lr[mask])
        acc_rel_rf = accuracy_score(y_test2[mask], y_pred_rf[mask])
        print(f"{rel:25s}  n={mask.sum():3d}   LR={acc_rel_lr:.3f}   RF={acc_rel_rf:.3f}")

    if (f1_rf, acc_rf) > (f1_lr, acc_lr):
        print("\n✅ RandomForest-per-relation is better (macro-F1 then accuracy).")
    else:
        print("\n✅ LogisticRegression-per-relation is better (macro-F1 then accuracy).")

    print("\nArtifacts saved in:", os.path.abspath(ART_DIR))
    print("SQLite cache used:", os.path.abspath(CACHE_DB))
    if os.path.exists(BAD_ROWS_CSV):
        print("Bad rows log:", os.path.abspath(BAD_ROWS_CSV))


if __name__ == "__main__":
    main()