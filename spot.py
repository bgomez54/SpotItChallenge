#!/usr/bin/env python3
"""
CSE 185 Spot-It solver.

Pipeline:
  1. Detect the two circular cards (Hough Circle Transform, contour fallback).
  2. Crop + mask each card.
  3. Send the full image + both card crops (+ a labeled sheet of the National
     Parks one-shot examples) to Claude for zero-shot recognition, constrained
     to the official class list.
  4. Snap the answer to a valid class name and write the Kaggle CSV.

Usage:
  python spotit.py images/ --out Gomez.csv
  python spotit.py my_photos/ --labels my_labels.csv          # score your own photos
  python spotit.py images/ --dry-run --debug-dir debug/        # detection only, no API calls

Requires ANTHROPIC_API_KEY in the environment.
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


def _pick_two(circles):
    """Pick the two best circles whose centers aren't nearly identical.
    Overlap is allowed (Tier 2 has overlapping cards)."""
    if not circles:
        return []
    first = circles[0]
    for c in circles[1:]:
        d = np.hypot(c[0] - first[0], c[1] - first[1])
        if d > 0.6 * min(c[2], first[2]):
            return [first, c]
    return [first]


def detect_hough(small):
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    gray = cv2.medianBlur(gray, 5)
    m = min(gray.shape[:2])
    found = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, dp=1.2, minDist=m * 0.25,
        param1=120, param2=45, minRadius=int(m * 0.15), maxRadius=int(m * 0.55),
    )
    if found is None:
        return []
    return _pick_two([tuple(map(float, c)) for c in found[0]])  # sorted by votes


def detect_contours(small):
    """Fallback: cards are bright, low-saturation blobs. Threshold and take the two
    largest roughly circular contours."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    s, v = hsv[..., 1], hsv[..., 2]
    whiteness = cv2.subtract(v, s)  # bright and unsaturated -> high
    _, mask = cv2.threshold(whiteness, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area_img = small.shape[0] * small.shape[1]
    cands = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 0.02 * area_img:
            continue
        (x, y), r = cv2.minEnclosingCircle(c)
        fill = a / (np.pi * r * r + 1e-6)  # 1.0 for a perfect circle
        if fill > 0.35:  # merged/overlapping cards still pass
            cands.append((fill * a, (x, y, r)))
    cands.sort(reverse=True)
    return _pick_two([c for _, c in cands])


def crop_card(img, x, y, r, out_size=768, pad=1.08):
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
    """Return (list_of_card_crops, method_used)."""
    small, s = _resize_max(img, 1000)
    circles, method = detect_hough(small), "hough"
    if len(circles) < 2:
        alt = detect_contours(small)
        if len(alt) > len(circles):
            circles, method = alt, "contour"
    crops = []
    for (x, y, r) in circles:
        c = crop_card(img, x / s, y / s, r / s)
        if c is not None:
            crops.append(c)
    return crops, (method if crops else "none")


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


class ClaudeClassifier:
    def __init__(self, model, ref_sheet=None, max_tokens=1500):
        import anthropic  # imported here so --dry-run works without the SDK
        self.client = anthropic.Anthropic(max_retries=6)
        self.model = model
        self.ref_sheet = ref_sheet
        self.max_tokens = max_tokens

    def classify(self, img, crops):
        content, names = [], []
        content.append(img_block(img)); names.append("the full photo")
        for i, c in enumerate(crops[:2]):
            content.append(img_block(c)); names.append(f"a close-up crop of card {i + 1}")
        if self.ref_sheet is not None:
            content.append(img_block(self.ref_sheet))
            names.append("a labeled reference sheet of National Parks deck symbols")
        image_list = "; ".join(f"image {i + 1} is {n}" for i, n in enumerate(names))
        if len(crops) < 2:
            image_list += " (automatic card cropping failed, rely on the full photo)"
        content.append({"type": "text", "text": PROMPT.format(
            image_list=image_list, standard=", ".join(STANDARD),
            parks=", ".join(PARKS), niners=", ".join(NINERS))})
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": content}],
        )
        return "".join(b.text for b in resp.content if b.type == "text")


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
    ap.add_argument("image_dir")
    ap.add_argument("--out", default="predictions.csv", help="output CSV (rename to LastName_LastName.csv)")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--oneshot-dir", default=None, help="folder of National Parks one-shot examples")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="cache.json", help="saves replies so reruns don't re-pay")
    ap.add_argument("--debug-dir", default=None, help="save card crops here (good for report figures)")
    ap.add_argument("--labels", default=None, help="CSV (ID,Class) of your own photos to score accuracy")
    ap.add_argument("--dry-run", action="store_true", help="detection only, no API calls")
    ap.add_argument("--fallback", default="pencil", help="class written if everything fails")
    args = ap.parse_args()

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
    clf = None if args.dry_run else ClaudeClassifier(args.model, ref_sheet)
    cache_key = lambda p: f"{args.model}|{p.name}"

    def work(p):
        img = cv2.imread(str(p))
        if img is None:
            return p.name, None, "unreadable"
        crops, method = extract_cards(img)
        if args.debug_dir:
            for i, c in enumerate(crops):
                cv2.imwrite(str(Path(args.debug_dir) / f"{p.stem}_card{i + 1}.jpg"), c)
        if args.dry_run:
            return p.name, None, method
        k = cache_key(p)
        with lock:
            reply = cache.get(k)
        if reply is None:
            reply = clf.classify(img, crops)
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
