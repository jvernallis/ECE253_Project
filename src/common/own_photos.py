"""Our own photos (Stage 3 as redesigned on 2026-12-02; see docs/decisions.md).

Source: a spreadsheet (data/Ece253_dataset.xlsx) with one photo per row, the picture
anchored in column A and its label in words in column B. The photos are single,
mostly clean captures (no degraded versions, no metadata), so they are used as CLEAN
inputs and degraded synthetically with the same Eq. 5 / ImageNet-C / Eq. 6 /
composite grids as Stage 2. Every result row is therefore source=synthetic,
dataset=own_photos.

Layout written by import_xlsx():
  data/raw/own/<class_folder>/r<row>.<ext>     the photo bytes, unchanged (not committed;
                                               shared as own.zip, see data/README.md)
  data/own_photos.csv                          manifest (committed): row, image_id, file,
                                               label_raw, class_name, folder, imagenet_idx,
                                               scene_id, fold, width, height
  image_id = own/<folder>/r<row>   (seeds the synthetic degradations)
  scene_id = own/<folder>/g<first row of group>: consecutive rows with the same class are
             one scene (e.g. six shots of one intersection), used for bootstrap
             resampling and kept together in one cross-validation fold.
"""
from __future__ import annotations

import io
import posixpath
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd

from .classes import ClassInfo

NS = {
    "m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
    "xdr": "http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
}
MANIFEST_COLS = ["row", "image_id", "file", "label_raw", "class_name", "folder", "imagenet_idx",
                 "scene_id", "fold", "width", "height"]


@dataclass
class SheetImage:
    row: int               # 1-based spreadsheet row
    label_raw: str
    media: str             # path of the image inside the xlsx archive
    data: bytes


# ------------------------------------------------------------------ xlsx parsing
def _rels(z: zipfile.ZipFile, part: str) -> dict[str, str]:
    """Relationship id -> absolute archive path, for an archive part like xl/workbook.xml."""
    d, f = posixpath.split(part)
    rp = posixpath.join(d, "_rels", f + ".rels")
    if rp not in z.namelist():
        return {}
    out = {}
    for r in ET.fromstring(z.read(rp)):
        tgt = r.get("Target")
        out[r.get("Id")] = tgt.lstrip("/") if tgt.startswith("/") else posixpath.normpath(posixpath.join(d, tgt))
    return out


def _cell_text(c: ET.Element, sst: list[str]) -> str:
    t = c.get("t")
    if t == "s":
        v = c.find("m:v", NS)
        return sst[int(v.text)] if v is not None else ""
    if t == "inlineStr":
        return "".join(x.text or "" for x in c.iter(f"{{{NS['m']}}}t"))
    v = c.find("m:v", NS)
    return v.text if v is not None and v.text else ""


def read_xlsx_images(xlsx: str | Path, sheet_index: int = 0) -> list[SheetImage]:
    """Pictures anchored in the sheet, each with the text label in its row.

    The label is the first non-empty text cell of the row. Raises if a row holds more
    than one picture or a picture's row has no label."""
    with zipfile.ZipFile(xlsx) as z:
        sst = []
        if "xl/sharedStrings.xml" in z.namelist():
            sst = ["".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t"))
                   for si in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        sheets = wb.find("m:sheets", NS)
        rid = sheets[sheet_index].get(f"{{{NS['r']}}}id")
        sheet_part = _rels(z, "xl/workbook.xml")[rid]
        sheet = ET.fromstring(z.read(sheet_part))
        labels: dict[int, str] = {}
        for row in sheet.iter(f"{{{NS['m']}}}row"):
            r = int(row.get("r"))
            for c in row.findall("m:c", NS):
                txt = _cell_text(c, sst).strip()
                if txt and not re.fullmatch(r"[-+0-9.eE]+", txt):
                    labels[r] = txt
                    break
        drawing = sheet.find("m:drawing", NS)
        if drawing is None:
            raise ValueError(f"{xlsx}: sheet has no pictures")
        sheet_rels = _rels(z, sheet_part)
        drawing_part = sheet_rels[drawing.get(f"{{{NS['r']}}}id")]
        drawing_rels = _rels(z, drawing_part)
        images: list[SheetImage] = []
        for anc in ET.fromstring(z.read(drawing_part)):
            blip = anc.find(".//a:blip", NS)
            frm = anc.find("xdr:from", NS)
            if blip is None or frm is None:
                continue
            row = int(frm.find("xdr:row", NS).text) + 1
            media = drawing_rels[blip.get(f"{{{NS['r']}}}embed")]
            if row not in labels:
                raise ValueError(f"{xlsx}: picture {media} in row {row} has no label")
            images.append(SheetImage(row, labels[row], media, z.read(media)))
    rows = [im.row for im in images]
    dup = sorted({r for r in rows if rows.count(r) > 1})
    if dup:
        raise ValueError(f"{xlsx}: rows with more than one picture: {dup}")
    return sorted(images, key=lambda im: im.row)


# ------------------------------------------------------------------ labels
def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def label_lookup(classes: list[ClassInfo]) -> dict[str, ClassInfo]:
    """Normalized spelling -> class: the ImageNet name, the folder (underscores as
    spaces) and every alias. Raises if one spelling points to two classes."""
    out: dict[str, ClassInfo] = {}
    for c in classes:
        for s in (c.name, c.folder.replace("_", " "), *c.aliases):
            k = _norm(s)
            if k in out and out[k] is not c:
                raise ValueError(f"spelling '{s}' maps to both {out[k].name} and {c.name}")
            out[k] = c
    return out


def normalize_label(raw: str, classes: list[ClassInfo]) -> ClassInfo:
    c = label_lookup(classes).get(_norm(raw))
    if c is None:
        raise KeyError(f"label '{raw}' is not in the class mapping (add it as an alias in configs/own_classes.yaml)")
    return c


# ------------------------------------------------------------------ scenes, folds
def scene_groups(rows: list[int], folders: list[str]) -> list[str]:
    """Consecutive spreadsheet rows with the same class form one scene."""
    out, start, prev = [], None, None
    for r, f in sorted(zip(rows, folders)):
        if prev is None or f != prev[1] or r != prev[0] + 1:
            start = r
        out.append((r, f"own/{f}/g{start:03d}"))
        prev = (r, f)
    by_row = dict(out)
    return [by_row[r] for r in rows]


def assign_folds(scene_ids: list[str], classes_of: list[str], n_folds: int = 5, seed: int = 253) -> list[int]:
    """Cross-validation fold per image. Whole scenes go to one fold; larger scenes are
    placed first, each into the fold that (1) does not yet hold its class, then (2) has
    the fewest images. Seeded tie order, so the assignment is reproducible."""
    size: dict[str, int] = {}
    cls: dict[str, str] = {}
    for s, c in zip(scene_ids, classes_of):
        size[s] = size.get(s, 0) + 1
        cls[s] = c
    rng = np.random.default_rng(seed)
    order = list(size)
    tie = {s: float(rng.random()) for s in sorted(order)}
    order.sort(key=lambda s: (-size[s], tie[s]))
    n_img = [0] * n_folds
    has: list[set[str]] = [set() for _ in range(n_folds)]
    fold_of: dict[str, int] = {}
    for s in order:
        k = min(range(n_folds), key=lambda f: (cls[s] in has[f], n_img[f], f))
        fold_of[s] = k
        n_img[k] += size[s]
        has[k].add(cls[s])
    return [fold_of[s] for s in scene_ids]


# ------------------------------------------------------------------ import / list
def import_xlsx(xlsx: str | Path, out_root: str | Path, classes: list[ClassInfo], n_folds: int = 5,
                seed: int = 253, rel_to: str | Path | None = None) -> pd.DataFrame:
    """Write every picture to out_root/<folder>/r<row>.<ext> (bytes unchanged, so EXIF
    is kept) and return the manifest. `file` paths are relative to rel_to (default:
    out_root's parent's parent, i.e. the repo root for data/raw/own)."""
    from PIL import Image, ImageOps

    out_root = Path(out_root)
    rel_to = Path(rel_to) if rel_to is not None else out_root.parent.parent
    ims = read_xlsx_images(xlsx)
    infos = [normalize_label(im.label_raw, classes) for im in ims]
    rows = [im.row for im in ims]
    scenes = scene_groups(rows, [c.folder for c in infos])
    folds = assign_folds(scenes, [c.folder for c in infos], n_folds, seed)
    recs = []
    for im, c, s, k in zip(ims, infos, scenes, folds):
        ext = Path(im.media).suffix.lower() or ".jpg"
        dst = out_root / c.folder / f"r{im.row:03d}{ext}"
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(im.data)
        with Image.open(io.BytesIO(im.data)) as pil:
            w, h = ImageOps.exif_transpose(pil).size
        try:
            rel = dst.resolve().relative_to(rel_to.resolve()).as_posix()
        except ValueError:
            rel = str(dst)
        recs.append({"row": im.row, "image_id": f"own/{c.folder}/r{im.row:03d}", "file": rel,
                     "label_raw": im.label_raw.strip(), "class_name": c.name, "folder": c.folder,
                     "imagenet_idx": c.imagenet_idx, "scene_id": s, "fold": k, "width": w, "height": h})
    return pd.DataFrame(recs, columns=MANIFEST_COLS)


@dataclass
class OwnPhoto:
    image_id: str
    scene_id: str
    path: Path
    class_folder: str
    label: int
    fold: int


def list_own(manifest: str | Path, classes: list[ClassInfo], root: str | Path | None = None) -> list[OwnPhoto]:
    """Photos from the manifest; `file` is resolved against root (default: repo root)."""
    from .config import REPO_ROOT

    root = Path(root) if root is not None else REPO_ROOT
    by_folder = {c.folder: c for c in classes}
    df = pd.read_csv(manifest)
    out = []
    for r in df.itertuples(index=False):
        if r.folder not in by_folder:
            raise KeyError(f"manifest folder {r.folder} is not in the class file")
        p = Path(r.file)
        out.append(OwnPhoto(r.image_id, r.scene_id, p if p.is_absolute() else root / p, r.folder,
                            by_folder[r.folder].imagenet_idx, int(r.fold)))
    return out
