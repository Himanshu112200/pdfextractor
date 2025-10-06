import argparse
import os
from pathlib import Path
from typing import List, Optional, Tuple

import fitz  # PyMuPDF
import torch
import pandas as pd
from PIL import Image
from transformers import Pix2StructForConditionalGeneration, Pix2StructProcessor
import cv2
import shutil
import numpy as np
try:
    from doclayout_yolo import YOLOv10
    DOCLAYOUT_AVAILABLE = True
except ImportError:
    DOCLAYOUT_AVAILABLE = False
from ultralytics import YOLO
import tempfile
import subprocess
import csv
import pdfplumber
BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "model"
DEFAULT_OUTPUT_ROOT = BASE_DIR / "output"


def _expand_bbox_safely(x0: int, y0: int, x1: int, y1: int, w: int, h: int, extra_frac: float = 0.0, extra_px: int = 0) -> Tuple[int, int, int, int]:
    bw = max(1, x1 - x0)
    bh = max(1, y1 - y0)
    pad_x = int(max(extra_px, extra_frac * bw))
    pad_y = int(max(extra_px, extra_frac * bh))
    nx0 = max(0, x0 - pad_x)
    ny0 = max(0, y0 - pad_y)
    nx1 = min(w, x1 + pad_x)
    ny1 = min(h, y1 + pad_y)
    if nx1 <= nx0 or ny1 <= ny0:
        return x0, y0, x1, y1
    return nx0, ny0, nx1, ny1


def _needs_border_expand(crop_bgr: np.ndarray, band: int = 3, edge_ratio_thresh: float = 0.008) -> bool:
    try:
        if crop_bgr is None or crop_bgr.size == 0:
            return False
        h, w = crop_bgr.shape[:2]
        if h < 10 or w < 10:
            return False
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        b = max(1, min(band, min(h, w) // 20))
        mask = np.zeros_like(edges, dtype=np.uint8)
        mask[:b, :] = 1
        mask[-b:, :] = 1
        mask[:, :b] = 1
        mask[:, -b:] = 1
        border_edges = int(np.sum((edges > 0) & (mask > 0)))
        border_pixels = int(np.sum(mask))
        ratio = border_edges / max(1, border_pixels)
        return ratio > edge_ratio_thresh
    except Exception:
        return False


def _expand_bbox_sides_safely(x0: int, y0: int, x1: int, y1: int, w: int, h: int, left: int = 0, top: int = 0, right: int = 0, bottom: int = 0) -> Tuple[int, int, int, int]:
    nx0 = max(0, x0 - max(0, int(left)))
    ny0 = max(0, y0 - max(0, int(top)))
    nx1 = min(w, x1 + max(0, int(right)))
    ny1 = min(h, y1 + max(0, int(bottom)))
    if nx1 <= nx0 or ny1 <= ny0:
        return x0, y0, x1, y1
    return nx0, ny0, nx1, ny1


def _text_touching_borders_expand_amounts(crop_bgr: np.ndarray) -> Tuple[int, int, int, int]:
    try:
        if crop_bgr is None or crop_bgr.size == 0:
            return 0, 0, 0, 0
        h, w = crop_bgr.shape[:2]
        if h < 24 or w < 24:
            return 0, 0, 0, 0
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        # Binarize text (black text on white background common in PDFs)
        _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Clean small noise
        k = max(1, min(h, w) // 200)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, 1 + 2 * k), max(1, 1 + 2 * k)))
        bin_inv = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, kernel, iterations=1)

        strip_w = max(4, int(0.02 * w))
        strip_h = max(4, int(0.02 * h))

        def count_textlike(cc_mask) -> Tuple[int, list]:
            contours, _ = cv2.findContours(cc_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            candidates = []
            for c in contours:
                x, y, cw, ch = cv2.boundingRect(c)
                area = cw * ch
                if area == 0:
                    continue
                if ch < max(6, int(0.012 * h)) or ch > int(0.25 * h):
                    continue
                if cw < max(3, int(0.008 * w)) or cw > int(0.35 * w):
                    continue
                aspect = cw / max(1, ch)
                if aspect < 0.15 or aspect > 6.0:
                    continue
                if area > 0.06 * w * h:
                    continue
                candidates.append((x, y, cw, ch))
            return len(candidates), candidates

        # Left
        left_mask = bin_inv[:, :strip_w]
        l_count, l_cands = count_textlike(left_mask)
        # Right
        right_mask = bin_inv[:, -strip_w:]
        r_count, r_cands = count_textlike(right_mask)
        # Top
        top_mask = bin_inv[:strip_h, :]
        t_count, t_cands = count_textlike(top_mask)
        # Bottom
        bot_mask = bin_inv[-strip_h:, :]
        b_count, b_cands = count_textlike(bot_mask)

        def calc_amount(cands, axis: str) -> int:
            if not cands:
                return 0
            med_h = int(np.median([ch for (_, _, _, ch) in cands]))
            med_w = int(np.median([cw for (_, _, cw, _) in cands]))
            # Expand by about 60% of glyph size, capped to 3% of dimension
            if axis == "x":
                cap = max(2, int(0.03 * w))
                return min(cap, max(2, int(0.6 * med_w)))
            else:
                cap = max(2, int(0.03 * h))
                return min(cap, max(2, int(0.6 * med_h)))

        left_amt = calc_amount(l_cands, "x") if l_count >= 1 else 0
        right_amt = calc_amount(r_cands, "x") if r_count >= 1 else 0
        top_amt = calc_amount(t_cands, "y") if t_count >= 1 else 0
        bottom_amt = calc_amount(b_cands, "y") if b_count >= 1 else 0

        return left_amt, top_amt, right_amt, bottom_amt
    except Exception:
        return 0, 0, 0, 0


def _iterative_text_safe_expand(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, page_w: int, page_h: int, max_frac: float = 0.05, max_iter: int = 4) -> Tuple[int, int, int, int]:
    try:
        for _ in range(max_iter):
            crop = img[y0:y1, x0:x1]
            l, t, r, b = _text_touching_borders_expand_amounts(crop)
            if max(l, t, r, b) == 0:
                break
            cap_x = int(max_frac * max(1, x1 - x0))
            cap_y = int(max_frac * max(1, y1 - y0))
            x0, y0, x1, y1 = _expand_bbox_sides_safely(
                x0,
                y0,
                x1,
                y1,
                page_w,
                page_h,
                left=min(l, cap_x),
                top=min(t, cap_y),
                right=min(r, cap_x),
                bottom=min(b, cap_y),
            )
        return x0, y0, x1, y1
    except Exception:
        return x0, y0, x1, y1


def _expand_to_nearby_text(img: np.ndarray, x0: int, y0: int, x1: int, y1: int, page_w: int, page_h: int, max_frac: float = 0.08) -> Tuple[int, int, int, int]:
    try:
        crop_w = max(1, x1 - x0)
        crop_h = max(1, y1 - y0)
        max_x = int(max_frac * crop_w)
        max_y = int(max_frac * crop_h)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bin_inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        def find_text_in_strip(roi: np.ndarray, axis: str) -> Optional[Tuple[int, int]]:
            if roi.size == 0:
                return None
            k = max(1, min(roi.shape[:2]) // 200)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(1, 1 + 2 * k), max(1, 1 + 2 * k)))
            clean = cv2.morphologyEx(roi, cv2.MORPH_OPEN, kernel, iterations=1)
            contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            chosen = None
            best_area = 0
            for c in contours:
                x, y, cw, ch = cv2.boundingRect(c)
                area = cw * ch
                if area == 0:
                    continue
                if axis == "x":
                    if ch < 6 or ch > int(0.3 * crop_h):
                        continue
                else:
                    if cw < 4 or cw > int(0.3 * crop_w):
                        continue
                if area > best_area:
                    best_area = area
                    chosen = (x, y, cw, ch)
            if chosen is None:
                return None
            x, y, cw, ch = chosen
            return (x, y)

        # Left strip
        xs = max(0, x0 - max_x)
        left_roi = bin_inv[y0:y1, xs:x0]
        if left_roi.size > 0 and find_text_in_strip(left_roi, "x") is not None:
            x0 = xs
        # Right strip
        xe = min(page_w, x1 + max_x)
        right_roi = bin_inv[y0:y1, x1:xe]
        if right_roi.size > 0 and find_text_in_strip(right_roi, "x") is not None:
            x1 = xe
        # Top strip
        ys = max(0, y0 - max_y)
        top_roi = bin_inv[ys:y0, x0:x1]
        if top_roi.size > 0 and find_text_in_strip(top_roi, "y") is not None:
            y0 = ys
        # Bottom strip
        ye = min(page_h, y1 + max_y)
        bot_roi = bin_inv[y1:ye, x0:x1]
        if bot_roi.size > 0 and find_text_in_strip(bot_roi, "y") is not None:
            y1 = ye
        return x0, y0, x1, y1
    except Exception:
        return x0, y0, x1, y1


def export_page_images(pdf_path: str, out_dir: Path, dpi: int = 200) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    image_paths: List[Path] = []
    doc = fitz.open(pdf_path)
    try:
        for page_index in range(len(doc)):
            page = doc.load_page(page_index)
            pix = page.get_pixmap(dpi=dpi)
            img_path = out_dir / f"page_{page_index+1:03d}.png"
            pix.save(img_path.as_posix())
            image_paths.append(img_path)
    finally:
        doc.close()
    return image_paths


def extract_embedded_images(pdf_path: str, out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    doc = fitz.open(pdf_path)
    try:
        for page_index in range(len(doc)):
            page = doc.load_page(page_index)
            images = page.get_images(full=True)
            for img_idx, img in enumerate(images, start=1):
                xref = img[0]
                try:
                    base = doc.extract_image(xref)
                except Exception:
                    continue
                img_bytes = base.get("image")
                ext = base.get("ext", "png")
                if not img_bytes:
                    continue
                out_path = out_dir / f"page_{page_index+1:03d}_img_{img_idx:03d}.{ext}"
                with open(out_path, "wb") as f:
                    f.write(img_bytes)
                saved.append(out_path)
    finally:
        doc.close()
    return saved


def parse_markdown_table_to_df(md_text: str) -> Optional[pd.DataFrame]:
    lines = [ln.strip() for ln in md_text.splitlines() if ln.strip()]
    if not lines or "|" not in "".join(lines):
        return None
    table_lines: List[str] = []
    for ln in lines:
        if "|" in ln:
            cells = [c.strip() for c in ln.strip("|").split("|")]
            # Skip separator rows like |---|:--| etc.
            if all(set(c) <= {"-", ":"} and len(c) >= 3 for c in cells):
                continue
            table_lines.append(",".join(cells))
    if not table_lines:
        return None
    try:
        from io import StringIO

        csv_like = "\n".join(table_lines)
        df = pd.read_csv(StringIO(csv_like))
        df = df.dropna(axis=0, how="all").dropna(axis=1, how="all")
        return None if df.empty else df
    except Exception:
        return None


def run_deplot_on_dir(images_dir: Path, out_dir: Path, model_id: str, max_new_tokens: int = 768) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    (out_dir / "csv").mkdir(parents=True, exist_ok=True)

    device = torch.device("cpu")
    processor = Pix2StructProcessor.from_pretrained(model_id)
    model = Pix2StructForConditionalGeneration.from_pretrained(model_id)
    model.to(device)
    model.eval()

    def list_images(d: Path) -> List[Path]:
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
        return sorted([p for p in d.iterdir() if p.suffix.lower() in exts])

    csv_paths: List[Path] = []
    for img_path in list_images(images_dir):
        try:
            image = Image.open(img_path).convert("RGB")
            prompt = "Generate underlying data table of the figure at the image."
            inputs = processor(images=image, text=prompt, return_tensors="pt")
            with torch.inference_mode():
                output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
            text = processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            # Save raw text
            with open((out_dir / "raw" / (img_path.stem + ".txt")).as_posix(), "w", encoding="utf-8") as f:
                f.write(text + "\n")
            # Try parsing to CSV
            df = parse_markdown_table_to_df(text)
            if df is not None and not df.empty:
                csv_path = out_dir / "csv" / f"{img_path.stem}.csv"
                df.to_csv(csv_path.as_posix(), index=False)
                csv_paths.append(csv_path)
        except KeyboardInterrupt:
            raise
        except Exception:
            # Skip failures for individual images
            pass
    return csv_paths


def _select_largest_reasonable_bbox(contours, width: int, height: int) -> Optional[Tuple[int, int, int, int]]:
    image_area = width * height
    best = None
    best_area = 0
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < 0.05 * image_area or area > 0.95 * image_area:
            continue
        aspect = w / max(h, 1)
        if aspect < 0.35 or aspect > 3.0:
            continue
        if area > best_area:
            best_area = area
            best = (x, y, w, h)
    return best


def auto_crop_images(src_dir: Path, dst_dir: Path, padding: int = 0, pad_frac: float = 0.0, strict_boundary: bool = False) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    def nms(boxes: List[Tuple[int, int, int, int]], scores: List[float], iou_thresh: float = 0.3):
        if len(boxes) == 0:
            return []
        boxes_np = np.array([[x, y, x + w, y + h] for (x, y, w, h) in boxes], dtype=np.float32)
        scores_np = np.array(scores, dtype=np.float32)
        idxs = scores_np.argsort()[::-1]
        picked = []
        while len(idxs) > 0:
            i = idxs[0]
            picked.append(i)
            if len(idxs) == 1:
                break
            rest = idxs[1:]
            xx1 = np.maximum(boxes_np[i, 0], boxes_np[rest, 0])
            yy1 = np.maximum(boxes_np[i, 1], boxes_np[rest, 1])
            xx2 = np.minimum(boxes_np[i, 2], boxes_np[rest, 2])
            yy2 = np.minimum(boxes_np[i, 3], boxes_np[rest, 3])
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            area_i = (boxes_np[i, 2] - boxes_np[i, 0]) * (boxes_np[i, 3] - boxes_np[i, 1])
            area_rest = (boxes_np[rest, 2] - boxes_np[rest, 0]) * (boxes_np[rest, 3] - boxes_np[rest, 1])
            union = area_i + area_rest - inter
            iou = inter / np.maximum(union, 1e-6)
            idxs = rest[iou < iou_thresh]
        return [boxes[k] for k in picked]

    for p in sorted([p for p in src_dir.iterdir() if p.suffix.lower() in exts]):
        try:
            img = cv2.imread(p.as_posix())
            if img is None:
                continue
            h, w = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            edges = cv2.Canny(gray, 35, 110)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            dil = cv2.dilate(edges, kernel, iterations=2)
            cnts, _ = cv2.findContours(dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            # Score each contour by line density and corner density
            cand_boxes: List[Tuple[int, int, int, int]] = []
            cand_scores: List[float] = []
            image_area = w * h
            for c in cnts:
                x, y, cw, ch = cv2.boundingRect(c)
                area = cw * ch
                if area < 0.04 * image_area or area > 0.95 * image_area:
                    continue
                aspect = cw / max(ch, 1)
                if aspect < 0.3 or aspect > 4.0:
                    continue
                roi = gray[y : y + ch, x : x + cw]
                roi_edges = cv2.Canny(roi, 50, 150)
                lines = cv2.HoughLinesP(
                    roi_edges,
                    1,
                    np.pi / 180,
                    threshold=22,
                    minLineLength=max(12, min(cw, ch) // 8),
                    maxLineGap=10,
                )
                num_lines = 0 if lines is None else len(lines)
                corners = cv2.goodFeaturesToTrack(roi, maxCorners=200, qualityLevel=0.01, minDistance=5)
                num_corners = 0 if corners is None else len(corners)
                score = 0.6 * (num_lines / 20.0) + 0.4 * (num_corners / 200.0)
                # Lowered thresholds to catch thinner diagrams/tables
                if num_lines >= 2 or num_corners >= 10:
                    cand_boxes.append((x, y, cw, ch))
                    cand_scores.append(float(score))

            # Fallback to largest bbox if nothing detected
            if not cand_boxes:
                bbox = _select_largest_reasonable_bbox(cnts, w, h)
                if bbox is not None:
                    cand_boxes = [bbox]
                    cand_scores = [1.0]

            # NMS and save crops
            selected = nms(cand_boxes, cand_scores, iou_thresh=0.3)
            if not selected:
                selected = cand_boxes

            for i, (x, y, cw, ch) in enumerate(selected, start=1):
                # Exact detected bounding rectangle with optional fractional padding
                extra_x = int(pad_frac * cw)
                extra_y = int(pad_frac * ch)
                x0 = max(0, x - extra_x)
                y0 = max(0, y - extra_y)
                x1 = min(w, x + cw + extra_x)
                y1 = min(h, y + ch + extra_y)
                if x1 <= x0 or y1 <= y0:
                    continue
                crop = img[y0:y1, x0:x1]
                if not strict_boundary:
                    # If borders cut glyphs, expand only the sides with text; iterate with tight caps
                    if _needs_border_expand(crop):
                        x0, y0, x1, y1 = _iterative_text_safe_expand(img, x0, y0, x1, y1, w, h, max_frac=0.05, max_iter=3)
                        x0, y0, x1, y1 = _expand_to_nearby_text(img, x0, y0, x1, y1, w, h, max_frac=0.08)
                        crop = img[y0:y1, x0:x1]
                out_name = f"{p.stem}_roi_{i:02d}{p.suffix}"
                cv2.imwrite((dst_dir / out_name).as_posix(), crop)
        except Exception:
            # On any error, just copy the original page image to inspect later
            shutil.copy2(p.as_posix(), (dst_dir / p.name).as_posix())
    return dst_dir


def tighten_to_content(crop_bgr: np.ndarray, min_size_ratio: float = 0.15) -> np.ndarray:
    """
    Tighten crop to actual content and filter out tiny/useless crops.
    
    Args:
        crop_bgr: Input crop image
        min_size_ratio: Minimum size as ratio of original (0.15 = 15%)
    
    Returns:
        Tightened crop or original if too small
    """
    try:
        h, w = crop_bgr.shape[:2]
        original_area = h * w
        
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        # Remove uniform margins by thresholding on gradient
        grad = cv2.Laplacian(gray, cv2.CV_16S, ksize=3)
        grad = cv2.convertScaleAbs(grad)
        _, thr = cv2.threshold(grad, 0, 255, cv2.THRESH_OTSU)
        # Close gaps to form solid regions
        k = max(3, min(h, w) // 100)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
        mask = cv2.morphologyEx(thr, cv2.MORPH_CLOSE, kernel, iterations=2)
        # Keep the largest connected component
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return crop_bgr
        c = max(cnts, key=cv2.contourArea)
        x, y, cw, ch = cv2.boundingRect(c)
        
        # Check if tightened crop is too small - likely just text/label
        tight_area = cw * ch
        if tight_area < min_size_ratio * original_area:
            return None  # Signal to skip this crop
        
        # Add tiny safety padding back
        pad = max(2, min(h, w) // 200)
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(w, x + cw + pad)
        y1 = min(h, y + ch + pad)
        return crop_bgr[y0:y1, x0:x1]
    except Exception:
        return crop_bgr


def extract_heading_from_band(page: fitz.Page, band_rect: fitz.Rect) -> str:
    # Prefer text blocks sorted top->bottom within the band
    blocks = []
    try:
        for b in page.get_text("blocks"):
            r = fitz.Rect(b[:4])
            if r.intersects(band_rect):
                txt = (b[4] or "").strip()
                if txt:
                    blocks.append((r.y0, txt))
    except Exception:
        pass
    if not blocks:
        return ""
    blocks.sort(key=lambda x: x[0])
    # return topmost line; optionally truncate
    heading = blocks[0][1]
    return heading[:160]


def purge_previous_outputs(out_dir: Path) -> None:
    for d in [out_dir / "pages_cropped", out_dir / "embedded_cropped", out_dir / "tables_pdfplumber", out_dir / "charts_deplot", out_dir / "pages", out_dir / "embedded"]:
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)


def run_yolo_layout_on_dir(
    src_dir: Path,
    dst_dir: Path,
    model_name: str = "yolov8n-docseg.pt",
    conf: float = 0.25,
    iou: float = 0.5,
    pad: int = 12,
    include_pictures: bool = False,
    include_tables: bool = False,
    pad_frac: float = 0.0,
    pdf_path: Optional[str] = None,
    dpi: int = 200,
    heading_margin: float = 0.08,
    use_doclayout: bool = False,
    strict_boundary: bool = False,
) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    
    # Use DocLayout-YOLO if requested
    if use_doclayout:
        print("  Using DocLayout-YOLO for better detection...")
        doclayout_path = MODEL_DIR / "doclayout_yolo_docstructbench_imgsz1024.pt"
        if DOCLAYOUT_AVAILABLE and doclayout_path.exists():
            try:
                from doclayout_yolo import YOLOv10
                model = YOLOv10(doclayout_path.as_posix())
            except Exception:
                print("  ⚠️ DocLayout import failed, falling back to generic YOLO")
                model = YOLO(model_name)
        else:
            print("  ⚠️ DocLayout model not available, falling back to generic YOLO")
            model = YOLO(model_name)
    else:
        model = YOLO(model_name)
    # Resolve label ids for target classes
    name_to_id = {str(v).lower(): k for k, v in model.names.items()}
    target_labels = set()
    # charts/graphs by default; optionally include pictures/photos and tables
    base_keys = ["chart", "graph", "plot", "diagram", "figure"]
    picture_keys = ["picture", "photo", "image"] if include_pictures else []
    table_keys = ["table"] if include_tables else []
    for key in base_keys + picture_keys + table_keys:
        for n, idx in name_to_id.items():
            if key in n:
                target_labels.add(idx)

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    pdf_doc = fitz.open(pdf_path) if pdf_path else None
    for p in sorted([p for p in src_dir.iterdir() if p.suffix.lower() in exts]):
        img = cv2.imread(p.as_posix())
        if img is None:
            continue
        h, w = img.shape[:2]
        results = model.predict(source=img, conf=conf, iou=iou, verbose=False)
        if not results:
            continue
        det = results[0]
        if det.boxes is None:
            continue
        boxes = det.boxes.xyxy.cpu().numpy()
        cls = det.boxes.cls.cpu().numpy().astype(int)
        keep = [i for i, c in enumerate(cls) if (not target_labels) or (c in target_labels)]
        if not keep:
            continue
        saved_count = 0
        for k in keep:
            x1, y1, x2, y2 = boxes[k]
            # Exact YOLO box with optional fractional padding to avoid boundary cuts
            bw = int(x2 - x1)
            bh = int(y2 - y1)
            extra_x = int(pad_frac * bw)
            extra_y = int(pad_frac * bh)
            x0 = max(0, int(x1) - extra_x)
            y0 = max(0, int(y1) - extra_y)
            x3 = min(w, int(x2) + extra_x)
            y3 = min(h, int(y2) + extra_y)
            
            # Filter out very small boxes (likely text/labels)
            box_w = x3 - x0
            box_h = y3 - y0
            box_area = box_w * box_h
            page_area = h * w
            
            # More lenient filtering for medical charts which can be various sizes
            # Skip only if extremely small (less than 1% of page)
            if box_area < 0.01 * page_area:
                continue
            # Lower minimum pixel dimensions for smaller charts
            if box_w < 80 or box_h < 80:  # increased from 50 to 80 for quality
                continue
            aspect = box_w / max(box_h, 1)
            # More lenient aspect ratio for various chart types
            if aspect > 20 or aspect < 0.05:  # skip very thin boxes (likely lines/borders)
                continue
            
            crop = img[y0:y3, x0:x3]
            if not strict_boundary:
                if _needs_border_expand(crop):
                    l, t, r, b = _text_touching_borders_expand_amounts(crop)
                    if max(l, t, r, b) > 0:
                        x0, y0, x3, y3 = _expand_bbox_sides_safely(x0, y0, x3, y3, w, h, l, t, r, b)
                    else:
                        x0, y0, x3, y3 = _iterative_text_safe_expand(img, x0, y0, x3, y3, w, h, max_frac=0.05, max_iter=3)
                    x0, y0, x3, y3 = _expand_to_nearby_text(img, x0, y0, x3, y3, w, h, max_frac=0.08)
                    crop = img[y0:y3, x0:x3]
            
            # Skip very small crops before any processing
            if crop.shape[0] < 100 or crop.shape[1] < 100:
                continue
            
            # Use exact YOLO-detected bounding box without any extra margins
            
            saved_count += 1
            out_name = f"{p.stem}_yolo_{saved_count:02d}{p.suffix}"
            cv2.imwrite((dst_dir / out_name).as_posix(), crop)
    if pdf_doc is not None:
        pdf_doc.close()
    return dst_dir


def main():
    parser = argparse.ArgumentParser(
        description="Extract page/embedded images and chart data (CSV) from a PDF (no tables)"
    )
    parser.add_argument("pdf", help="Path to input PDF")
    parser.add_argument("--out", default=None, help="Output directory (default: demo/output/<pdf_stem>)")
    parser.add_argument("--dpi", type=int, default=300, help="DPI for page images")
    parser.add_argument("--model", default="google/deplot", help="Hugging Face model id (only if CSV export is enabled)")
    parser.add_argument("--max-new-tokens", type=int, default=768, help="Generation token limit for CSV export")
    parser.add_argument(
        "--sources",
        choices=["pages", "embedded", "both"],
        default="pages",
        help="Which images to pass to the chart extractor",
    )
    parser.add_argument("--use-yolo", action="store_true", help="Use YOLOv8 doc layout model to detect figure/chart regions (recommended)")
    parser.add_argument("--yolo-model", default="yolov8n-docseg.pt", help="Ultralytics model name or path for document layout")
    parser.add_argument("--yolo-conf", type=float, default=0.20, help="YOLO confidence threshold (0.15-0.25 recommended for meaningful diagrams)")
    parser.add_argument("--yolo-iou", type=float, default=0.5, help="YOLO NMS IoU threshold")
    parser.add_argument("--include-figures", action="store_true", help="Also include generic pictures/photos in detection (off by default)")
    parser.add_argument("--include-tables", action="store_true", help="Also include tables in YOLO detection (off by default)")
    parser.add_argument("--use-doclayout", action="store_true", help="Use DocLayout-YOLO for better detection (recommended)")
    # pdffigures2 support removed to simplify the pipeline
    parser.add_argument(
        "--crop-charts",
        action="store_true",
        help="Auto-crop images to detected chart region before digitization",
    )
    parser.add_argument("--crop-pad-frac", type=float, default=0.0, help="Add fractional padding around detected crops (e.g., 0.02 = 2%) to avoid boundary cuts")
    parser.add_argument("--strict-boundary", dest="strict_boundary", action="store_true", help="Do not expand or pad crops; keep exactly detected boundaries")
    parser.add_argument("--loose-boundary", dest="strict_boundary", action="store_false", help="Allow content-aware, text-only expansion when borders cut labels")
    parser.set_defaults(strict_boundary=True)
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Remove intermediate image folders after extraction",
    )
    parser.add_argument("--export-csv", action="store_true", help="Also run a pretrained model (DePlot) over cropped charts to output CSVs")
    parser.add_argument("--keep-raw", action="store_true", help="Keep raw model outputs (only relevant if --export-csv)")
    parser.add_argument("--extract-tables", action="store_true", help="Extract tables via pdfplumber (CSV + cropped images)")
    parser.add_argument(
        "--keep-only-crops",
        action="store_true",
        help="After completion, delete everything in --out except cropped images (and CSVs if exported)",
    )
    parser.add_argument(
        "--save-intermediate",
        action="store_true",
        help="Save intermediate page/embedded images (by default they are kept in temp and discarded)",
    )
    args = parser.parse_args()

    # Default to only final crops unless explicitly overridden
    if not args.clean_output:
        args.clean_output = True
    if not args.keep_only_crops:
        args.keep_only_crops = True

    pdf_path = os.path.abspath(args.pdf)
    pdf_stem = Path(pdf_path).stem
    out_dir = Path(args.out) if args.out else (DEFAULT_OUTPUT_ROOT / f"output-{pdf_stem}")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Use temporary dirs unless user requests saving intermediates
    tmp_pages_ctx = None
    tmp_emb_ctx = None
    if args.save_intermediate:
        pages_dir = out_dir / "pages"
        embedded_dir = out_dir / "embedded"
    else:
        tmp_pages_ctx = tempfile.TemporaryDirectory()
        tmp_emb_ctx = tempfile.TemporaryDirectory()
        pages_dir = Path(tmp_pages_ctx.name)
        embedded_dir = Path(tmp_emb_ctx.name)
    charts_dir = out_dir / "charts_deplot"
    tables_dir = out_dir / "tables_pdfplumber"

    # Always start fresh as requested
    purge_previous_outputs(out_dir)

    print("[1/3] Exporting page images...")
    export_page_images(pdf_path, pages_dir, dpi=args.dpi)

    if args.sources in ("embedded", "both"):
        print("[2/3] Extracting embedded images from PDF...")
        extract_embedded_images(pdf_path, embedded_dir)

    print("[3/3] Detecting and cropping chart/diagram regions...")
    pages_input = pages_dir
    embedded_input = embedded_dir
    heading_csv = None
    if args.include_figures:
        # Create a headings.csv if user will likely want headings
        heading_csv = open((out_dir / "headings.csv").as_posix(), "w", newline="", encoding="utf-8")
        heading_writer = csv.writer(heading_csv)
        heading_writer.writerow(["page", "crop_path", "heading"])
    else:
        heading_writer = None

    if args.use_yolo:
        if args.sources in ("pages", "both"):
            pages_input = run_yolo_layout_on_dir(
                pages_dir,
                out_dir / "pages_cropped",
                model_name=args.yolo_model,
                conf=args.yolo_conf,
                iou=args.yolo_iou,
                include_pictures=args.include_figures,
                include_tables=args.include_tables,
                pad_frac=args.crop_pad_frac,
                pdf_path=pdf_path,
                dpi=args.dpi,
                use_doclayout=args.use_doclayout,
                strict_boundary=args.strict_boundary,
            )
        if args.sources in ("embedded", "both"):
            embedded_input = run_yolo_layout_on_dir(
                embedded_dir,
                out_dir / "embedded_cropped",
                model_name=args.yolo_model,
                conf=args.yolo_conf,
                iou=args.yolo_iou,
                include_pictures=args.include_figures,
                include_tables=args.include_tables,
                pad_frac=args.crop_pad_frac,
                pdf_path=pdf_path,
                dpi=args.dpi,
                use_doclayout=args.use_doclayout,
                strict_boundary=args.strict_boundary,
            )
    elif args.crop_charts:
        if args.sources in ("pages", "both"):
            pages_input = auto_crop_images(pages_dir, out_dir / "pages_cropped", pad_frac=args.crop_pad_frac, strict_boundary=args.strict_boundary)
        if args.sources in ("embedded", "both"):
            embedded_input = auto_crop_images(embedded_dir, out_dir / "embedded_cropped", pad_frac=args.crop_pad_frac, strict_boundary=args.strict_boundary)

    if args.export_csv:
        print("[Optional] Running DePlot for CSV digitization...")
        if args.sources in ("pages", "both"):
            run_deplot_on_dir(pages_input, charts_dir / "pages", args.model, args.max_new_tokens)
        if args.sources in ("embedded", "both"):
            run_deplot_on_dir(embedded_input, charts_dir / "embedded", args.model, args.max_new_tokens)

    if args.extract_tables:
        print("[Optional] Extracting tables with pdfplumber...")
        tables_dir.mkdir(parents=True, exist_ok=True)
        with pdfplumber.open(pdf_path) as pdf:
            for page_index, page in enumerate(pdf.pages, start=1):
                try:
                    # extract table data
                    tables = page.extract_tables()
                    for t_idx, table in enumerate(tables, start=1):
                        if not table:
                            continue
                        df = pd.DataFrame(table)
                        if df.empty:
                            continue
                        csv_out = tables_dir / f"page_{page_index:03d}_table_{t_idx:02d}.csv"
                        df.to_csv(csv_out.as_posix(), index=False, header=False)
                    # attempt to locate tables via lines (to crop images)
                    im = page.to_image(resolution=args.dpi)
                    # use extracted tables' bounding boxes if available via page.find_tables
                    found = page.find_tables()
                    if found:
                        for t_idx, ft in enumerate(found, start=1):
                            b = ft.bbox  # (x0, top, x1, bottom)
                            x0, y0, x1, y1 = map(int, b)
                            if x1 > x0 and y1 > y0:
                                crop = im.original.crop((x0, y0, x1, y1))
                                out_img = tables_dir / f"page_{page_index:03d}_table_{t_idx:02d}.png"
                                crop.save(out_img.as_posix())
                except Exception:
                    continue

    if heading_csv:
        heading_csv.close()

    if args.clean_output and args.save_intermediate:
        # Remove only intermediate source images; keep cropped outputs as final artifacts
        for d in [pages_dir, embedded_dir]:
            if d.exists():
                shutil.rmtree(d, ignore_errors=True)
        if args.export_csv and not args.keep_raw:
            # Remove raw predictions, keep only CSVs
            for d in [(charts_dir / "pages" / "raw"), (charts_dir / "embedded" / "raw")]:
                if d.exists():
                    shutil.rmtree(d, ignore_errors=True)

    # Final selective cleanup: keep only expected artifacts
    if args.keep_only_crops:
        allowed = {"pages_cropped", "embedded_cropped"}
        if args.export_csv:
            allowed.add("charts_deplot")
        for item in out_dir.iterdir():
            name = item.name
            if name == ".DS_Store":
                item.unlink(missing_ok=True)
                continue
            if name not in allowed:
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    try:
                        item.unlink()
                    except Exception:
                        pass
        # If CSVs are kept, remove any non-CSV subfolders (like raw) to be strict
        if args.export_csv and (charts_dir.exists()):
            for sub in [charts_dir / "pages" / "raw", charts_dir / "embedded" / "raw"]:
                if sub.exists():
                    shutil.rmtree(sub, ignore_errors=True)

    print("Done. Outputs in:", out_dir)


if __name__ == "__main__":
    main()


