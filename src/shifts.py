"""Part B: controlled dataset shifts on LUMOS, following the GOOD split design.

Every shift is one *split*: a family x a severity level. A split is a manifest
(one row per image) with a `split_role` in GOOD's five partitions:

    train    model_train patients  (Part A classifier was fit on these)   in-distribution
    id_val   model_val patients    (Part A picked its best epoch on these) in-distribution
    id_test  det_ref patients      (never seen by any model)               in-distribution
    ood_val  half of target pool   (shift applied)                         out-of-distribution
    ood_test other half of target  (shift applied)                         out-of-distribution

The evaluation pool is never touched here (it is sealed until Part E).
"""
from __future__ import annotations

import hashlib
import io

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter

SEED = 42
ROLES = ["train", "id_val", "id_test", "ood_val", "ood_test"]
ID_ROLES = ["train", "id_val", "id_test"]
OOD_ROLES = ["ood_val", "ood_test"]
LEVELS = ["mild", "moderate", "strong"]

# ---------------------------------------------------------------------------
# Severity knobs (the brief asks for >= 3 levels per family)
# ---------------------------------------------------------------------------
ACQ_PARAMS = {   # "new scanner": gamma, Gaussian noise (sd, 0-1 scale), blur radius (px @512), JPEG quality
    "mild":     dict(gamma=1.3, noise=0.03, blur=0.6, jpeg=70),
    "moderate": dict(gamma=1.7, noise=0.06, blur=1.2, jpeg=40),
    "strong":   dict(gamma=2.2, noise=0.10, blur=2.0, jpeg=20),
}
VIEW_FRAC = {"mild": 0.25, "moderate": 0.5, "strong": 1.0}          # fraction of OOD batch that is lateral
LABEL_PRIORS = {                                                     # target P(Y) = [Normal, Osteopenia, Osteoporosis]
    "mild":     [0.30, 0.30, 0.40],
    "moderate": [0.20, 0.20, 0.60],
    "strong":   [0.10, 0.10, 0.80],
}
CONCEPT_DELTA = {"mild": 0.25, "moderate": 0.5, "strong": 1.0}      # WHO cut-offs moved up by delta (stricter)
SPURIOUS_Q = {"mild": 0.6, "moderate": 0.8, "strong": 0.95}         # P(marker agrees with label) in ID data

FAMILY_INFO = {
    "none":        ("-",        "no shift: target pool as it is (sets false-positive rates)"),
    "acquisition": ("P(X)",     "covariate / new scanner: gamma + noise + blur + JPEG on target images"),
    "view":        ("P(X)",     "covariate / view: model trained on AP, a fraction of target images are lateral"),
    "label":       ("P(Y)",     "label (prior) shift: target class mix resampled towards osteoporosis"),
    "concept":     ("P(Y|X)",   "concept shift: target relabelled with stricter WHO T-score cut-offs"),
    "spurious":    ("P(Y|Xind)", "spurious: corner marker agrees with label in q of ID images, random in target"),
}


def severity_value(family: str, level: str) -> float:
    return {"none": 0.0,
            "acquisition": LEVELS.index(level) + 1 if level in LEVELS else 0,
            "view": VIEW_FRAC.get(level, 0),
            "label": LABEL_PRIORS.get(level, [0])[-1],
            "concept": CONCEPT_DELTA.get(level, 0),
            "spurious": SPURIOUS_Q.get(level, 0)}[family]


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def parse_tscore(s: pd.Series) -> pd.Series:
    """'(3.108)' -> -3.108, '0.608 ' -> 0.608 (the sheet writes negatives in brackets)."""
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float)
    t = s.astype(str).str.strip().str.replace(r"^\((.*)\)$", r"-\1", regex=True)
    return pd.to_numeric(t, errors="coerce")


def who_label(t, delta: float = 0.0):
    """WHO rule on a T-score with both cut-offs moved by delta (delta>0 = stricter)."""
    t = np.asarray(t, dtype=float)
    return np.where(t <= -2.5 + delta, 2, np.where(t < -1.0 + delta, 1, 0))


# ---------------------------------------------------------------------------
# Image perturbations (applied on the fly to the 512x512 PNG, before resize)
# ---------------------------------------------------------------------------
def _seed_of(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def acquisition_transform(img: Image.Image, params: dict, key: str) -> Image.Image:
    """Label-independent 'new scanner' change. Deterministic per image (seeded by key)."""
    x = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    x = x ** params["gamma"]                                       # contrast / gamma curve
    im = Image.fromarray((x * 255).astype(np.uint8))
    if params["blur"] > 0:
        im = im.filter(ImageFilter.GaussianBlur(params["blur"]))   # softer detector / focal spot
    x = np.asarray(im, dtype=np.float32) / 255.0
    rng = np.random.default_rng(_seed_of(key, "noise"))
    x = np.clip(x + rng.normal(0, params["noise"], x.shape), 0, 1)  # quantum noise
    im = Image.fromarray((x * 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=int(params["jpeg"]))       # lossy archive / PACS compression
    buf.seek(0)
    return Image.open(buf).convert("L")


CORNERS = ["TL", "TR", "BL"]          # class 0 -> top-left, 1 -> top-right, 2 -> bottom-left
MARKER_FRAC = 0.11                    # square side as a fraction of image size (56 px at 512)


def paint_marker(img: Image.Image, corner: str) -> Image.Image:
    if not corner or corner not in CORNERS:
        return img
    im = img.convert("L").copy()
    W, H = im.size
    s, m = int(MARKER_FRAC * W), int(0.02 * W)
    x0 = m if corner in ("TL", "BL") else W - m - s
    y0 = m if corner in ("TL", "TR") else H - m - s
    ImageDraw.Draw(im).rectangle([x0, y0, x0 + s, y0 + s], fill=255)
    return im


def image_fn(img, row):
    """What common.PngDataset calls on each image: applies the row's 'perturb' and 'marker'."""
    p = row.get("perturb", "")
    if isinstance(p, str) and p in ACQ_PARAMS:
        img = acquisition_transform(img, ACQ_PARAMS[p], row["image"])
    mk = row.get("marker", "")
    if isinstance(mk, str) and mk:
        img = paint_marker(img, mk)
    return img


# ---------------------------------------------------------------------------
# Partitions
# ---------------------------------------------------------------------------
def first_image_per_view(images: pd.DataFrame) -> pd.DataFrame:
    """One AP and one LAT image per patient (lowest file index), as columns."""
    im = images[images["view"].isin(["AP", "LAT"])].sort_values(["patient_id", "file_index"])
    first = im.groupby(["patient_id", "view"]).first()["image_id"].unstack()
    return first.reindex(columns=["AP", "LAT"]).rename(columns={"AP": "ap_image", "LAT": "lat_image"})


def base_partitions(patients: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Patient -> GOOD role. Target pool split 50/50 into ood_val / ood_test, stratified by label."""
    from sklearn.model_selection import train_test_split
    p = patients.copy()
    role_map = {"model_train": "train", "model_val": "id_val", "det_ref": "id_test"}
    p["split_role"] = p["ref_role"].map(role_map)
    tgt = p[p["pool"] == "target"]
    v, t = train_test_split(tgt["patient_id"], test_size=0.5, stratify=tgt["label"], random_state=seed)
    p.loc[p["patient_id"].isin(v), "split_role"] = "ood_val"
    p.loc[p["patient_id"].isin(t), "split_role"] = "ood_test"
    assert p.loc[p["pool"] == "evaluation", "split_role"].isna().all(), "evaluation pool must stay sealed"
    return p[p["split_role"].notna()]


def build_manifest(family: str, level: str, parts: pd.DataFrame, views: pd.DataFrame,
                   seed: int = SEED) -> pd.DataFrame:
    """One manifest (one row per image) for a family x level."""
    rng = np.random.default_rng(_seed_of(seed, family, level))
    p = parts.join(views, on="patient_id")
    rows = []
    for role in ROLES:
        q = p[p["split_role"] == role].copy()
        ood = role in OOD_ROLES
        q["view"], q["image_id"] = "AP", q["ap_image"]
        q["label_original"] = q["label"]
        q["perturb"], q["marker"] = "", ""

        if ood and family == "view":
            f = VIEW_FRAC[level]
            has_lat = q["lat_image"].notna().values
            n_lat = int(round(f * len(q)))
            idx_lat = rng.permutation(np.flatnonzero(has_lat))[:n_lat]
            use_lat = np.zeros(len(q), bool)
            use_lat[idx_lat] = True
            q.loc[use_lat, "view"] = "LAT"
            q.loc[use_lat, "image_id"] = q.loc[use_lat, "lat_image"]
            if f >= 1.0:
                q = q[use_lat]

        if ood and family == "label":
            prior = np.array(LABEL_PRIORS[level])
            counts = np.bincount(q["label"].astype(int), minlength=3)
            n = int(np.floor(min(counts[k] / prior[k] for k in range(3) if prior[k] > 0)))
            keep = []
            for k in range(3):
                ids = q.index[q["label"] == k].to_numpy()
                keep += list(rng.permutation(ids)[:int(round(n * prior[k]))])
            q = q.loc[sorted(keep)]

        if ood and family == "concept":
            q["label"] = who_label(q["t_value"], CONCEPT_DELTA[level])

        if ood and family == "acquisition":
            q["perturb"] = level

        if family == "spurious":
            y = q["label"].astype(int).to_numpy()
            if ood:      # correlation broken: marker corner independent of label
                mk = rng.integers(0, 3, len(q))
            else:        # agrees with label with probability q, else one of the other two corners
                agree = rng.random(len(q)) < SPURIOUS_Q[level]
                other = (y + rng.integers(1, 3, len(q))) % 3
                mk = np.where(agree, y, other)
            q["marker"] = [CORNERS[k] for k in mk]

        q = q[q["image_id"].notna()]
        rows.append(q)

    m = pd.concat(rows, ignore_index=True)
    m["family"], m["severity"] = family, level
    m["severity_value"] = severity_value(family, level)
    m["label"] = m["label"].astype(int)
    cols = ["patient_id", "image_id", "split_role", "family", "severity", "severity_value",
            "view", "label", "label_original", "perturb", "marker", "sex", "age"]
    m = m[cols].rename(columns={"image_id": "image"})
    assert m.groupby("patient_id")["split_role"].nunique().max() == 1, "a patient is in two partitions"
    return m


def all_splits():
    yield "none", "none"
    for fam in ["acquisition", "view", "label", "concept", "spurious"]:
        for lv in LEVELS:
            yield fam, lv


# ---------------------------------------------------------------------------
# Two-sample test on embeddings: MMD with an RBF kernel + permutation p-value
# ---------------------------------------------------------------------------
def _sqdist(A, B):
    return np.maximum((A * A).sum(1)[:, None] + (B * B).sum(1)[None, :] - 2 * A @ B.T, 0)


def mmd2_unbiased(K, n):
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    m = K.shape[0] - n
    return ((Kxx.sum() - np.trace(Kxx)) / (n * (n - 1))
            + (Kyy.sum() - np.trace(Kyy)) / (m * (m - 1)) - 2 * Kxy.mean())


def mmd_test(X, Y, n_perm: int = 500, seed: int = SEED):
    """Returns (MMD^2, permutation p-value). Bandwidth: median pairwise distance."""
    Z = np.vstack([X, Y]).astype(np.float64)
    D = _sqdist(Z, Z)
    bw = np.median(D[np.triu_indices_from(D, 1)])
    K = np.exp(-D / max(bw, 1e-12))
    n = len(X)
    stat = mmd2_unbiased(K, n)
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        pi = rng.permutation(len(Z))
        null[i] = mmd2_unbiased(K[np.ix_(pi, pi)], n)
    return float(stat), float((1 + (null >= stat).sum()) / (1 + n_perm))


def prior(y) -> np.ndarray:
    y = np.asarray(y, int)
    return np.bincount(y, minlength=3) / max(len(y), 1)


def fmt_prior(p) -> str:
    return "/".join(f"{v:.2f}" for v in p)
