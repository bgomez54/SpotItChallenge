#!/usr/bin/env python3
"""
CSE 185 Spot-It solver.

Pipeline:
  1. Detect the two circular cards (Hough Circle Transform, contour fallback).
  2. Crop + mask each card.
  3. Send the full image + both card crops (+ a labeled sheet of the National
     Parks one-shot examples) to a vision-language model (Gemini free tier by
     default, or Claude) for zero-shot recognition, constrained to the class list.
  4. Snap the answer to a valid class name and write the Kaggle CSV.

Usage:
  python spotit.py --list-models                               # which Gemini models your key can use
  python spotit.py images/ --dry-run --debug-dir debug/        # detection only, no API calls
  python spotit.py my_photos/ --labels my_labels.csv           # score your own photos
  python spotit.py images/ --out Gomez.csv                     # submission

Gemini: GEMINI_API_KEY env var (free key from aistudio.google.com).
Claude: --provider claude, ANTHROPIC_API_KEY env var.
"""

import argparse
import base64
import csv
import difflib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------
# Class lists (exact Kaggle spellings)
# --------------------------------------------------------------------------
STANDARD = """lightbulb anchor apple cheese spiderweb spider tree babybottle snowman lips
candle cactus lock carrot knight cat dog scissors key trebleclef clock clown ladybug heart
pencil dolphin dinosaur hand dragon lightning bird exclamationpoint eye fire flower
fourleafclover ghost greensplats hammer icecube igloo leaf moon skull snowflake sun
sunglasses car tortoise stopsign water zebra questionmark compassrose basketball
gingerbreadman cap""".split()

PARKS = """hikingboots mountainlion chokecherry lynx snowyegret campfire bearprint coyoteprint
prairiedog alligator pricklypear backpack grizzlybear oakleafandacorn columbine carabiner
bluebonnet waterbottle lantern elk orchid firefly treefrog quail pelican
joshuatreeleafandflower grayfox pitcherplant sunflower bison poppy monkeyflower bat
sequoialeafandcone deerprint badger rabbitprint bumblebee skunk rattlesnake compass
hornedlizard bighornsheep kangaroorat aspenleafandflower tent sleepingbag red-tailedhawk
pawpaw tortoise otter sycamoreleafandflower binoculars plumerialeafandflower birdprint
forget-me-nots owl""".split()

NINERS = """football 50yardline nflshield stadium whistle referee penaltyflag scoreboard
goalpost yardagemarker playboard touchdown sack hike americanflag watercooler snackvendor
headphones lockers nfclogo tickets sanfrancisco49erslogo sanfrancisco49erswordmark helmet
homejersey roadjersey foreverfaithful megaphone cheerleader number1fan foamfinger pennant
mouthguard jacket shoulderpads gloves cleats waterbottle quarterback runningback kicker
tackle huddle california thecitybythebay stateflag goldengatebridge hollywood lombardstreet
rowhome palmtrees chinatown wharf sunshine californiaroll grapes trolley""".split()

ALL_CLASSES = sorted(set(STANDARD + PARKS + NINERS))
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".heic", ".tif", ".tiff"}


# --------------------------------------------------------------------------
# Card detection
# --------------------------------------------------------------------------
def _resize_max(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return img, 1.0
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), s


def card_mask(small):
    """Bright, unsaturated pixels = card paper. Otsu on (V - S) adapts to each photo."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    wh = cv2.subtract(hsv[..., 2], hsv[..., 1])
    t, _ = cv2.threshold(wh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (wh > max(t, 120)).astype(np.uint8)


def ring_frac(mask, x, y, r0, r1):
    """Fraction of an annulus (r0..r1 around x,y) that is card-white. Off-image counts as not white."""
    h, w = mask.shape
    R = int(r1) + 2
    x0, y0, x1, y1 = max(int(x) - R, 0), max(int(y) - R, 0), min(int(x) + R, w), min(int(y) + R, h)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    yy, xx = np.mgrid[y0:y1, x0:x1]
    d = np.hypot(xx - x, yy - y)
    sel = (d >= r0) & (d < r1)
    return float(mask[y0:y1, x0:x1][sel].sum()) / max(np.pi * (r1 * r1 - r0 * r0), 1.0)


def detect_circles(small, mask):
    """Hough candidates, each verified: a real card has a white rim just inside the circle
    and (usually) non-white just outside. Returns up to 2 circles, best first."""
    g = cv2.medianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), 5)
    m = min(g.shape)
    cands = []
    for p2 in (40, 30, 22):  # progressively more sensitive
        f = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=m * 0.04, param1=100,
                             param2=p2, minRadius=int(m * 0.05), maxRadius=int(m * 0.5))
        if f is not None:
            cands += [tuple(map(float, c)) for c in f[0][:60]]
        if len(cands) >= 40:
            break
    scored = []
    for (x, y, r) in cands:
        rim = ring_frac(mask, x, y, 0.82 * r, 0.97 * r)
        outside = ring_frac(mask, x, y, 1.06 * r, 1.22 * r)
        body = ring_frac(mask, x, y, 0, 0.97 * r)
        if rim > 0.75 and body > 0.5:
            scored.append(((rim - 0.6 * outside) * r, (x, y, r)))
    scored.sort(key=lambda t: -t[0])
    if not scored:
        return []
    best = scored[0][1]
    for _, c in scored[1:]:
        d = np.hypot(c[0] - best[0], c[1] - best[1])
        if 0.7 < c[2] / best[2] < 1.4 and d > 0.75 * max(c[2], best[2]):
            return [best, c]
    return [best]


def card_region(small, mask, pad=0.12):
    """Bounding box around all card-like white blobs (works even when cards overlap)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    solid = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(solid)
    H, W = mask.shape
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < 0.004 * H * W:
            continue
        fill = mask[lab == i].mean()  # cards have coloured symbols -> not 100% white
        if 0.3 < fill < 0.97 and 0.3 < w / max(h, 1) < 3.3:
            boxes.append((a, x, y, x + w, y + h))
    if not boxes:
        return None
    boxes.sort(reverse=True)
    boxes = [b for b in boxes if b[0] > 0.15 * boxes[0][0]][:3]
    x0, y0 = min(b[1] for b in boxes), min(b[2] for b in boxes)
    x1, y1 = max(b[3] for b in boxes), max(b[4] for b in boxes)
    p = int(pad * max(x1 - x0, y1 - y0))
    return max(x0 - p, 0), max(y0 - p, 0), min(x1 + p, W), min(y1 + p, H)


def crop_card(img, x, y, r, out_size=768, pad=1.15):
    """Square crop around a circle; pixels outside the circle are painted white."""
    r_pad = int(r * pad)
    x, y = int(x), int(y)
    h, w = img.shape[:2]
    canvas = np.full((2 * r_pad, 2 * r_pad, 3), 255, np.uint8)
    x0, y0, x1, y1 = x - r_pad, y - r_pad, x + r_pad, y + r_pad
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    mask = np.zeros(canvas.shape[:2], np.uint8)
    cv2.circle(mask, (r_pad, r_pad), r_pad, 255, -1)
    canvas[mask == 0] = 255
    return cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_AREA)


def extract_cards(img):
    """Returns (crops, method).
    - 'circles': two separate cards found -> two circular card crops
    - 'zoom':    cards overlap / unclear -> one zoomed crop around all card regions
    - 'none':    nothing found -> only the full photo is used"""
    small, s = _resize_max(img, 1000)
    mask = card_mask(small)
    circles = detect_circles(small, mask)
    if len(circles) == 2:
        (xa, ya, ra), (xb, yb, rb) = circles
        if np.hypot(xa - xb, ya - yb) > 0.95 * (ra + rb):  # not overlapping
            crops = [crop_card(img, x / s, y / s, r / s) for x, y, r in circles]
            if all(c is not None for c in crops):
                return crops, "circles"
    box = card_region(small, mask)
    if box is not None:
        x0, y0, x1, y1 = (int(v / s) for v in box)
        if (x1 - x0) * (y1 - y0) < 0.8 * img.shape[0] * img.shape[1]:  # only if it actually zooms in
            return [img[y0:y1, x0:x1].copy()], "zoom"
    return [], "none"


# --------------------------------------------------------------------------
# One-shot reference sheet (National Parks examples -> one labeled grid image)
# --------------------------------------------------------------------------
def build_reference_sheet(folder, tile=150, cols=10):
    folder = Path(folder)
    if not folder.is_dir():
        return None
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXTS)
    tiles = []
    for p in files:
        im = cv2.imread(str(p))
        if im is None:
            continue
        name = snap_to_class(p.stem, PARKS) or p.stem
        h, w = im.shape[:2]
        sc = (tile - 4) / max(h, w)
        im = cv2.resize(im, (max(1, int(w * sc)), max(1, int(h * sc))), interpolation=cv2.INTER_AREA)
        t = np.full((tile + 22, tile, 3), 255, np.uint8)
        oy, ox = (tile - im.shape[0]) // 2, (tile - im.shape[1]) // 2
        t[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
        cv2.putText(t, name[:22], (3, tile + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.rectangle(t, (0, 0), (tile - 1, tile + 21), (200, 200, 200), 1)
        tiles.append(t)
    if not tiles:
        return None
    rows = []
    for i in range(0, len(tiles), cols):
        row = tiles[i:i + cols]
        row += [np.full_like(tiles[0], 255)] * (cols - len(row))
        rows.append(np.hstack(row))
    return np.vstack(rows)


# --------------------------------------------------------------------------
# Claude
# --------------------------------------------------------------------------
def to_b64_jpeg(img, max_side=1568, quality=90):
    img, _ = _resize_max(img, max_side)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return base64.standard_b64encode(buf.tobytes()).decode()


def img_block(img):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": to_b64_jpeg(img)}}


PROMPT = """You are solving the card game Spot It. The photo contains two circular Spot It cards. \
Any two Spot It cards share EXACTLY ONE symbol (it may differ in size and rotation between the cards).

Images provided: {image_list}

The cards come from one of three decks. Valid answers (use these exact spellings):
Standard deck: {standard}
National Parks deck: {parks}
49ers deck: {niners}

Hints for name meanings: "greensplats" = green paint splats, "water" = water droplet, \
"icecube" = ice cube, "compassrose" = compass rose, "number1fan" = #1 fan, \
"foreverfaithful" = "Forever Faithful" text/badge, "thecitybythebay" = city skyline by the bay, \
"playboard" = play-diagram whiteboard.

Steps:
1. Decide which deck the cards come from.
2. List every symbol on card 1 using valid names, then every symbol on card 2.
3. Find the one symbol on both cards. Double-check it really appears on both.
4. End your reply with exactly one final line:  ANSWER: <name>"""


def build_request(img, crops, ref_sheet):
    """Return (list_of_images, prompt_text) shared by every backend."""
    images, names = [img], ["the full photo"]
    if len(crops) == 1:
        images.append(crops[0]); names.append("a zoomed-in view of the cards (they may overlap)")
    for i, c in enumerate(crops[:2] if len(crops) == 2 else []):
        images.append(c); names.append(f"a close-up crop of card {i + 1}")
    if ref_sheet is not None:
        images.append(ref_sheet)
        names.append("a labeled reference sheet of National Parks deck symbols")
    image_list = "; ".join(f"image {i + 1} is {n}" for i, n in enumerate(names))
    if not crops:
        image_list += " (automatic card cropping failed, rely on the full photo)"
    text = PROMPT.format(image_list=image_list, standard=", ".join(STANDARD),
                         parks=", ".join(PARKS), niners=", ".join(NINERS))
    return images, text


class QuotaExhausted(Exception):
    pass


class RateLimiter:
    """Keeps requests under the free tier's requests-per-minute cap."""
    def __init__(self, rpm):
        self.interval = 60.0 / rpm if rpm else 0
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_t)
            self.next_t = t + self.interval
        time.sleep(max(0, t - now))


class GeminiClassifier:
    """Google Gemini via the free tier (key from aistudio.google.com, no billing needed)."""
    def __init__(self, model, ref_sheet=None, rpm=5):
        from google import genai  # pip install google-genai
        from google.genai import types
        self.types = types
        self.client = genai.Client()  # reads GEMINI_API_KEY (or GOOGLE_API_KEY)
        self.model, self.ref_sheet = model, ref_sheet
        self.limiter = RateLimiter(rpm)

    def classify(self, img, crops):
        images, text = build_request(img, crops, self.ref_sheet)
        parts = [self.types.Part.from_bytes(data=base64.standard_b64decode(to_b64_jpeg(im)),
                                            mime_type="image/jpeg") for im in images]
        parts.append(text)
        for attempt in range(6):
            self.limiter.wait()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=parts)
                return resp.text or ""
            except Exception as e:
                msg = str(e)
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    if "PerDay" in msg or "per day" in msg.lower():
                        raise QuotaExhausted(msg)
                    time.sleep(min(90, 15 * (attempt + 1)))  # per-minute limit: back off
                    continue
                if "404" in msg or "NOT_FOUND" in msg:
                    sys.exit(f"Model '{self.model}' not found. Run with --list-models to see valid names.")
                if attempt < 2 and ("500" in msg or "503" in msg or "UNAVAILABLE" in msg):
                    time.sleep(10)
                    continue
                raise
        raise QuotaExhausted("still rate-limited after retries")


class ClaudeClassifier:
    """Anthropic Claude (paid API credits from console.anthropic.com)."""
    def __init__(self, model, ref_sheet=None, max_tokens=1500):
        import anthropic  # pip install anthropic
        self.client = anthropic.Anthropic(max_retries=6)
        self.model, self.ref_sheet, self.max_tokens = model, ref_sheet, max_tokens

    def classify(self, img, crops):
        images, text = build_request(img, crops, self.ref_sheet)
        content = [img_block(im) for im in images] + [{"type": "text", "text": text}]
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": content}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")


DEFAULT_MODELS = {"gemini": "gemini-3.5-flash-lite", "claude": "claude-opus-5-5"}


def snap_to_class(text, classes=ALL_CLASSES):
    """Map free text to a valid class name (exact, then normalized, then fuzzy)."""
    if not text:
        return None
    t = text.strip().lower().strip(" .`*\"'")
    if t in classes:
        return t
    norm = re.sub(r"[^a-z0-9\-]", "", t)
    if norm in classes:
        return norm
    squash = {c.replace("-", ""): c for c in classes}
    if norm.replace("-", "") in squash:
        return squash[norm.replace("-", "")]
    m = difflib.get_close_matches(norm, classes, n=1, cutoff=0.6)
    return m[0] if m else None


def parse_answer(reply):
    m = re.findall(r"ANSWER:\s*([^\n]+)", reply, flags=re.I)
    if m:
        got = snap_to_class(m[-1])
        if got:
            return got
    # fallback: last valid class mentioned anywhere in the reply
    hits = [(mm.start(), c) for c in ALL_CLASSES for mm in re.finditer(rf"\b{re.escape(c)}\b", reply.lower())]
    return max(hits)[1] if hits else None


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def list_images(d):
    return sorted(p for p in Path(d).iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def load_labels(path):
    with open(path, newline="") as f:
        return {r["ID"].strip(): r["Class"].strip() for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description="Spot-It solver (CSE 185)")
    ap.add_argument("image_dir", nargs="?")
    ap.add_argument("--out", default="predictions.csv", help="output CSV (rename to LastName_LastName.csv)")
    ap.add_argument("--provider", choices=["gemini", "claude"], default="gemini",
                    help="gemini = free tier (default); claude = paid API")
    ap.add_argument("--model", default=None, help="model ID (see --list-models)")
    ap.add_argument("--list-models", action="store_true", help="print Gemini models your key can use")
    ap.add_argument("--rpm", type=float, default=5, help="max requests/minute (free tier is low)")
    ap.add_argument("--oneshot-dir", default=None, help="folder of National Parks one-shot examples")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default="cache.json", help="saves replies so reruns don't re-pay")
    ap.add_argument("--debug-dir", default=None, help="save card crops here (good for report figures)")
    ap.add_argument("--labels", default=None, help="CSV (ID,Class) of your own photos to score accuracy")
    ap.add_argument("--dry-run", action="store_true", help="detection only, no API calls")
    ap.add_argument("--fallback", default="pencil", help="class written if everything fails")
    args = ap.parse_args()
    args.model = args.model or DEFAULT_MODELS[args.provider]

    if args.list_models:
        from google import genai
        client = genai.Client()
        for m in client.models.list():
            acts = getattr(m, "supported_actions", None) or []
            if not acts or "generateContent" in acts:
                print(m.name.replace("models/", ""))
        return

    if not args.image_dir:
        sys.exit("Give the image folder, e.g. python spotit.py data/images")
    images = list_images(args.image_dir)
    if not images:
        sys.exit(f"No images found in {args.image_dir}")
    print(f"{len(images)} images")

    # auto-find one-shot folder next to images/ (Kaggle layout)
    oneshot = args.oneshot_dir
    if oneshot is None:
        guess = Path(args.image_dir).resolve().parent / "one_shot_examples"
        oneshot = str(guess) if guess.is_dir() else None
    ref_sheet = build_reference_sheet(oneshot) if oneshot else None
    if args.debug_dir:
        Path(args.debug_dir).mkdir(parents=True, exist_ok=True)
        if ref_sheet is not None:
            cv2.imwrite(str(Path(args.debug_dir) / "_reference_sheet.jpg"), ref_sheet)
    print("one-shot reference sheet:", "yes" if ref_sheet is not None else "no")

    cache = {}
    if Path(args.cache).exists() and not args.dry_run:
        cache = json.loads(Path(args.cache).read_text())
    lock = threading.Lock()
    if args.dry_run:
        clf = None
    elif args.provider == "gemini":
        clf = GeminiClassifier(args.model, ref_sheet, rpm=args.rpm)
    else:
        clf = ClaudeClassifier(args.model, ref_sheet)
    stop = threading.Event()  # set when the daily free quota runs out
    cache_key = lambda p: f"{args.model}|{p.name}"

    def work(p):
        img = cv2.imread(str(p))
        if img is None:
            return p.name, None, "unreadable"
        crops, method = extract_cards(img)
        if args.debug_dir:
            for i, c in enumerate(crops):
                cv2.imwrite(str(Path(args.debug_dir) / f"{p.stem}_{method}{i + 1}.jpg"), c)
        if args.dry_run:
            return p.name, None, method
        k = cache_key(p)
        with lock:
            reply = cache.get(k)
        if reply is None:
            if stop.is_set():
                return p.name, None, "skipped (quota)"
            try:
                reply = clf.classify(img, crops)
            except QuotaExhausted:
                stop.set()
                return p.name, None, "skipped (quota)"
            with lock:
                cache[k] = reply
                Path(args.cache).write_text(json.dumps(cache, indent=1))
        return p.name, parse_answer(reply), method

    results, methods = {}, {}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, p): p for p in images}
        for i, f in enumerate(as_completed(futs), 1):
            p = futs[f]
            try:
                name, pred, method = f.result()
            except Exception as e:  # keep going; one bad image shouldn't kill the run
                name, pred, method = p.name, None, f"error: {e}"
            results[name], methods[name] = pred, method
            print(f"[{i}/{len(images)}] {name}: {pred}  ({method})")

    from collections import Counter
    print("detection:", dict(Counter(m.split(':')[0] for m in methods.values())))
    if args.dry_run:
        return

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ID", "Class"])
        for p in images:
            w.writerow([p.name, results.get(p.name) or args.fallback])
    print("wrote", args.out)
    missing = sum(1 for p in images if not results.get(p.name))
    if stop.is_set():
        print(f"\n*** Daily free quota used up. {missing} images still need answers. "
              f"Run the same command again after midnight Pacific; finished images are cached "
              f"and won't be re-sent. Don't submit until 'missing' is 0. ***")
    elif missing:
        print(f"\nWarning: {missing} images got the fallback class '{args.fallback}'.")

    if args.labels:
        gt = load_labels(args.labels)
        scored = [(n, results.get(n), gt[n]) for n in gt if n in results]
        correct = sum(pr == t for _, pr, t in scored)
        print(f"\nAccuracy on {len(scored)} labeled images: {correct / max(1, len(scored)):.1%}")
        for n, pr, t in scored:
            if pr != t:
                print(f"  WRONG {n}: predicted {pr}, true {t}  ({methods[n]})")


if __name__ == "__main__":
    main()