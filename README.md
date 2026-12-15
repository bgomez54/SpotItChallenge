# Spot-It solver (CSE 185)

Hough circles → card crops → vision-language model (Gemini free tier by default) → Kaggle CSV.

## 1. Get a free Gemini key (no credit card)
1. Go to https://aistudio.google.com and sign in with a Google account.
2. Click **Get API key** → **Create API key**.
3. Do NOT link a billing account. Linking one moves you to the paid tier.

## 2. Setup (VS Code)

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install opencv-python numpy google-genai
export GEMINI_API_KEY=your_key_here    # Windows PowerShell: $env:GEMINI_API_KEY="your_key_here"
```

Put the Kaggle download next to the script:

```
spotit.py
data/
  images/              <- evaluation images
  one_shot_examples/   <- picked up automatically
```

## 3. Pick a model

```bash
python spotit.py --list-models
```

Default is `gemini-3.5-flash-lite`. If that name isn't in the list, pick the closest
"flash-lite" one and pass `--model <name>`. Check your exact limits at
https://aistudio.google.com/rate-limit:
- **Flash-Lite** models: higher daily limit, so the whole set fits in one day. Start here.
- **Flash** (non-Lite) models: usually more accurate but a very small daily limit.
  Spread it over several days if Flash-Lite's accuracy isn't good enough.

## 4. Run

```bash
# Check card detection on your own photos (free, no API calls). Look at the crops in debug/.
python spotit.py my_photos/ --dry-run --debug-dir debug/

# Accuracy on your OWN labeled photos (my_labels.csv has columns ID,Class)
python spotit.py my_photos/ --labels my_labels.csv --oneshot-dir data/one_shot_examples --cache my_cache.json

# Real submission
python spotit.py data/images/ --out LastName_LastName.csv
```

**If the daily quota runs out**, the script stops cleanly and tells you. Run the same
command again after midnight Pacific: finished images are saved in `cache.json` and
won't be sent again. Submit only when it reports 0 missing.

Other flags: `--rpm 5` (requests per minute; raise it if your limit is higher),
`--provider claude` (paid Anthropic API, needs `ANTHROPIC_API_KEY`),
`--cache` (delete the file to force fresh answers, e.g. after changing the model).

## Colab instead

```python
!pip install -q google-genai
from google.colab import userdata, drive
import os; os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")  # add under 🔑 Secrets
drive.mount('/content/drive')
!python /content/drive/MyDrive/spotit/spotit.py /content/drive/MyDrive/spotit/data/images --out /content/drive/MyDrive/spotit/LastName.csv --cache /content/drive/MyDrive/spotit/cache.json
```

## Rules reminder
Never use the evaluation images to tune prompts or detection. Tune on your own photos only.
In the report, cite Google Gemini (exact model name + date used) and OpenCV's Hough transform.
