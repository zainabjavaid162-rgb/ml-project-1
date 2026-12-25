"""Shared helpers for the LUMOS dataset-shift project (CS-871).

Used by eda.ipynb (Part A) and re-used later by Parts B-E:
  - DICOM -> normalised PNG conversion
  - clinical-sheet column detection + leakage guard
  - patient-level splitting
  - ResNet-18 model, training loop, embedding extraction
"""
from __future__ import annotations

import os
import re
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
SEED = 42
CLASS_NAMES = ["Normal", "Osteopenia", "Osteoporosis"]


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


# --------------------------------------------------------------------------
# Patient IDs: "lumos_x_007", "7", 7, "007" -> 7
# --------------------------------------------------------------------------
def to_pid(x) -> int | None:
    if pd.isna(x):
        return None
    m = re.findall(r"\d+", str(x))
    return int(m[-1]) if m else None


# --------------------------------------------------------------------------
# Clinical sheet: column detection + leakage guard
# --------------------------------------------------------------------------
# Anything that is a DXA measurement (or derived from it) must NEVER be a model
# or detector input. Patient height/weight/BMI are fine; vertebral height is not.
_FORBIDDEN_PATTERNS = [
    r"bmd", r"bmc", r"t[\s_\-]?score", r"z[\s_\-]?score", r"\barea\b",
    r"area", r"vert", r"\bl[1-4]", r"l[1-4][\s_\-]?l?[1-4]", r"dxa",
    r"width", r"\bt[\s_\-]?value", r"\bz[\s_\-]?value",
]


def is_forbidden(col: str) -> bool:
    c = str(col).lower()
    if c in {"height", "weight", "bmi", "age", "gender", "sex", "ethnicity"}:
        return False
    return any(re.search(p, c) for p in _FORBIDDEN_PATTERNS)


def guess_column(columns, patterns) -> str | None:
    """Return the first column whose lower-cased name matches any regex."""
    for p in patterns:
        for c in columns:
            if re.search(p, str(c).lower()):
                return c
    return None


def guess_clinical_columns(df: pd.DataFrame) -> dict:
    cols = list(df.columns)
    allowed = [c for c in cols if not is_forbidden(c)]
    return {
        "id": guess_column(cols, [r"^id$", r"patient.?id", r"^no\.?$", r"number", r"\bid\b", r"patient"]),
        "label": guess_column(allowed, [r"^label$", r"label", r"class", r"status", r"diagnos", r"osteopor", r"group"]),
        "age": guess_column(allowed, [r"^age", r"age"]),
        "sex": guess_column(allowed, [r"sex", r"gender"]),
        "bmi": guess_column(allowed, [r"bmi"]),
        "height": guess_column(allowed, [r"^height", r"height"]),
        "weight": guess_column(allowed, [r"^weight", r"weight"]),
    }


def assert_no_leakage(feature_cols) -> None:
    bad = [c for c in feature_cols if is_forbidden(c)]
    if bad:
        raise ValueError(f"Target leakage: DXA-derived columns used as inputs: {bad}")


# --------------------------------------------------------------------------
# DICOM handling
# --------------------------------------------------------------------------
HEADER_TAGS = [
    "ViewPosition", "SeriesDescription", "StudyDescription", "ProtocolName",
    "BodyPartExamined", "PatientOrientation", "ImageLaterality",
    "Rows", "Columns", "PhotometricInterpretation", "BitsStored",
    "Manufacturer", "ManufacturerModelName", "Modality", "PixelSpacing",
]


def _is_ct(path: Path) -> bool:
    return any(re.search(r"(^|[_\-\s])ct([_\-\s]|$)|lumos_ct", part.lower()) for part in path.parts)


def find_xray_files(root: str | Path) -> list[Path]:
    """All candidate X-ray DICOM files under root, whatever their naming.

    Accepts *.dcm / *.DCM / extension-less files; skips CT folders, hidden
    files, zips, spreadsheets, images, etc.
    """
    skip_ext = {".zip", ".xlsx", ".xls", ".csv", ".md", ".txt", ".png", ".jpg",
                ".jpeg", ".npy", ".npz", ".json", ".py", ".ipynb", ".pt"}
    out = []
    for f in Path(root).rglob("*"):
        if not f.is_file() or f.name.startswith(".") or f.suffix.lower() in skip_ext:
            continue
        if f.suffix.lower() not in (".dcm", ".dicom", "") or _is_ct(f):
            continue
        out.append(f)
    return sorted(out)


def _patient_from_path(f: Path) -> int | None:
    """Patient number from the nearest folder (or file) named like lumos_x_007 / 007."""
    for part in [f.parent.name, f.parent.parent.name, f.stem]:
        m = re.search(r"lumos[_\-]?x[_\-]?(\d+)", part.lower())
        if m:
            return int(m.group(1))
    return to_pid(f.parent.name) if re.fullmatch(r"\d+", f.parent.name) else None


def scan_dicoms(xray_root: str | Path) -> pd.DataFrame:
    """One row per X-ray file, with header fields (pixels not loaded)."""
    import pydicom
    files = find_xray_files(xray_root)
    if not files:
        raise FileNotFoundError(
            f"No X-ray DICOM files found under {xray_root}. Run the diagnostic cell "
            "above and send its output.")
    rows = []
    for f in files:
        r = {"path": str(f), "read_error": None}
        try:
            ds = pydicom.dcmread(str(f), stop_before_pixels=True, force=True)
            if not hasattr(ds, "Rows") and f.suffix == "":
                continue                      # extension-less non-DICOM junk
            for t in HEADER_TAGS:
                v = getattr(ds, t, None)
                r[t] = str(v) if v is not None else None
        except Exception as e:  # noqa: BLE001
            r["read_error"] = str(e)
        rows.append(r)
    df = pd.DataFrame(rows)
    paths = df["path"].map(Path)
    df["patient_id"] = paths.map(_patient_from_path)
    df["file_index"] = paths.map(lambda p: int(re.findall(r"\d+", p.stem)[-1]) if re.findall(r"\d+", p.stem) else -1)
    # stable, unique id: lumos_x_007_1 (works even if files are just "1.dcm")
    df["image_id"] = [f"lumos_x_{pid:03d}_{k}" if pid is not None else p.stem
                      for pid, k, p in zip(df["patient_id"], df["file_index"], paths)]
    dup = df["image_id"].duplicated(keep=False)
    df.loc[dup, "image_id"] = [f"{i}_{Path(p).stem}" for i, p in zip(df.loc[dup, "image_id"], df.loc[dup, "path"])]
    return df


def view_from_header(row) -> str | None:
    """Map DICOM header text to 'AP' or 'LAT' (None if undecidable)."""
    text = " ".join(str(row.get(t) or "") for t in
                    ["ViewPosition", "SeriesDescription", "StudyDescription", "ProtocolName"]).upper()
    if re.search(r"\bLAT|\bLL\b|\bRL\b|LATERAL|侧", text):
        return "LAT"
    if re.search(r"\bAP\b|\bPA\b|FRONT|正", text):
        return "AP"
    return None


def dicom_to_uint8(path: str | Path) -> np.ndarray:
    """Read a DICOM X-ray -> 2D uint8 array (bone = bright), robust windowing."""
    import pydicom
    from pydicom.pixels import apply_modality_lut, apply_voi_lut

    ds = pydicom.dcmread(path, force=True)
    arr = ds.pixel_array.astype(np.float32)
    try:
        arr = apply_modality_lut(arr, ds).astype(np.float32)
    except Exception:  # noqa: BLE001
        pass
    try:
        if "WindowCenter" in ds or "VOILUTSequence" in ds:
            arr = apply_voi_lut(arr, ds).astype(np.float32)
    except Exception:  # noqa: BLE001
        pass
    if arr.ndim == 3:  # RGB or multi-frame -> take first channel/frame
        arr = arr[..., 0] if arr.shape[-1] in (3, 4) else arr[0]
    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1)
    return (arr * 255).astype(np.uint8)


def pad_resize(img: np.ndarray, size: int = 512) -> np.ndarray:
    """Keep aspect ratio, resize longer side to `size`, zero-pad to square."""
    h, w = img.shape
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    small = np.array(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    out = np.zeros((size, size), dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0:y0 + nh, x0:x0 + nw] = small
    return out


def convert_all(images: pd.DataFrame, out_dir: str | Path, size: int = 512) -> pd.DataFrame:
    """Cache every DICOM as a square PNG. Returns images with a png_path column."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pngs, errs = [], []
    for p, iid in zip(images["path"], images["image_id"]):
        dst = out_dir / f"{iid}.png"
        err = None
        if not dst.exists():
            try:
                Image.fromarray(pad_resize(dicom_to_uint8(p), size)).save(dst)
            except Exception as e:  # noqa: BLE001
                err = str(e)
        pngs.append(str(dst) if dst.exists() else None)
        errs.append(err)
    images = images.copy()
    images["png_path"] = pngs
    images["convert_error"] = errs
    return images


# --------------------------------------------------------------------------
# Patient-level split
# --------------------------------------------------------------------------
def split_patients(patients: pd.DataFrame, label_col: str = "label",
                   fracs=(0.6, 0.2, 0.2), seed: int = SEED,
                   stratify_cols=("label",)) -> pd.DataFrame:
    """Assign each patient to reference / target / evaluation, stratified."""
    from sklearn.model_selection import train_test_split

    assert abs(sum(fracs) - 1) < 1e-9
    p = patients.copy()
    strat = p[list(stratify_cols)].astype(str).agg("_".join, axis=1)
    # fall back to label-only stratification if any stratum is too small
    if strat.value_counts().min() < 5:
        strat = p[label_col].astype(str)
    ref, rest = train_test_split(p, train_size=fracs[0], stratify=strat, random_state=seed)
    strat_rest = strat.loc[rest.index]
    tgt, ev = train_test_split(rest, train_size=fracs[1] / (fracs[1] + fracs[2]),
                               stratify=strat_rest, random_state=seed)
    p["pool"] = None
    p.loc[ref.index, "pool"] = "reference"
    p.loc[tgt.index, "pool"] = "target"
    p.loc[ev.index, "pool"] = "evaluation"
    return p


# --------------------------------------------------------------------------
# Model, data loading, training, embedding
# --------------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(img_size: int = 256, train: bool = False):
    from torchvision import transforms as T
    # NOTE: deliberately NO photometric augmentation (contrast/noise/blur).
    # Those are exactly the "new scanner" shifts of Part B family 1; if the
    # model is trained to be invariant to them, the shift becomes invisible.
    if train:
        geo = [T.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
               T.RandomRotation(5)]
    else:
        geo = [T.Resize(img_size)]
    return T.Compose(geo + [
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class PngDataset:
    """Dataset over a DataFrame with png_path (and optional label) columns.

    `image_fn` lets Part B apply perturbations (noise, blur, patch...) to the
    PIL image before the standard transform.
    """

    def __init__(self, df: pd.DataFrame, transform, label_col: str | None = "label", image_fn=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.label_col = label_col
        self.image_fn = image_fn

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["png_path"]).convert("L")
        if self.image_fn is not None:
            img = self.image_fn(img, r)
        x = self.transform(img)
        y = int(r[self.label_col]) if self.label_col and self.label_col in r and pd.notna(r[self.label_col]) else -1
        return x, y


def build_model(n_classes: int = 3, pretrained: bool = True):
    import torch.nn as nn
    from torchvision.models import resnet18, ResNet18_Weights
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, n_classes)
    return m


def train_model(model, train_df, val_df, img_size=256, epochs=15, lr=1e-4,
                batch_size=32, device=None, num_workers=2, log=print, image_fn=None):
    """Fine-tune; keep the weights with the best validation macro-F1.

    image_fn(img, row) is applied to every train/val image before the transform
    (Part B uses it to paint the spurious marker).
    """
    import copy
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader
    from sklearn.metrics import f1_score

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    g = torch.Generator().manual_seed(SEED)
    tl = DataLoader(PngDataset(train_df, get_transforms(img_size, True), image_fn=image_fn),
                    batch_size=batch_size, shuffle=True, num_workers=num_workers, generator=g)
    vl = DataLoader(PngDataset(val_df, get_transforms(img_size, False), image_fn=image_fn),
                    batch_size=batch_size, shuffle=False, num_workers=num_workers)

    counts = np.bincount(train_df["label"].astype(int), minlength=3).astype(np.float32)
    w = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best, best_state, history = -1.0, None, []
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
        sched.step()
        model.eval()
        ps, ys = [], []
        with torch.no_grad():
            for x, y in vl:
                ps.append(model(x.to(device)).argmax(1).cpu().numpy())
                ys.append(y.numpy())
        ps, ys = np.concatenate(ps), np.concatenate(ys)
        f1 = f1_score(ys, ps, average="macro")
        acc = (ps == ys).mean()
        history.append({"epoch": ep + 1, "train_loss": tot / len(train_df), "val_acc": acc, "val_f1": f1})
        log(f"epoch {ep + 1:2d}  loss {tot / len(train_df):.3f}  val_acc {acc:.3f}  val_macroF1 {f1:.3f}")
        if f1 > best:
            best, best_state = f1, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def embed(model, df: pd.DataFrame, img_size=256, batch_size=64, device=None,
          image_fn=None, num_workers=2):
    """Return (embeddings [N,512], softmax [N,3]) for rows of df.

    Part B calls this with image_fn=<perturbation> for acquisition/spurious shifts.
    """
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    backbone = nn.Sequential(*list(model.children())[:-1])  # everything up to avgpool
    dl = DataLoader(PngDataset(df, get_transforms(img_size, False), label_col=None, image_fn=image_fn),
                    batch_size=batch_size, shuffle=False, num_workers=num_workers)
    embs, probs = [], []
    with torch.no_grad():
        for x, _ in dl:
            x = x.to(device)
            z = backbone(x).flatten(1)
            embs.append(z.cpu().numpy())
            probs.append(torch.softmax(model.fc(z), 1).cpu().numpy())
    return np.concatenate(embs), np.concatenate(probs)
