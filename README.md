# Spot-It solver (CSE 185)

Hough circles → card crops → Claude zero-shot → Kaggle CSV.

## Setup (VS Code, recommended)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install opencv-python numpy anthropic
export ANTHROPIC_API_KEY=sk-ant-...   # Windows PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
```

Put the Kaggle download next to the script so it looks like:

```
spotit.py
data/
  images/              <- evaluation images
  one_shot_examples/   <- picked up automatically
```

## Run

```bash
# 1. Check card detection only (free, no API calls). Look at the crops in debug/.
python spotit.py my_photos/ --dry-run --debug-dir debug/

# 2. Score accuracy on your OWN labeled photos (my_labels.csv has ID,Class)
python spotit.py my_photos/ --labels my_labels.csv --oneshot-dir data/one_shot_examples

# 3. Real submission
python spotit.py data/images/ --out LastName_LastName.csv
```

Useful flags: `--model claude-sonnet-5-5` (cheaper, for comparisons in the report),
`--workers 4` (parallel requests), `--cache cache.json` (reruns don't pay twice; delete it to force fresh calls).

## Colab instead

```python
!pip install -q anthropic
from google.colab import userdata, drive
import os; os.environ["ANTHROPIC_API_KEY"] = userdata.get("ANTHROPIC_API_KEY")  # add under 🔑 Secrets
drive.mount('/content/drive')
!python /content/drive/MyDrive/spotit/spotit.py /content/drive/MyDrive/spotit/data/images --out /content/drive/MyDrive/spotit/LastName.csv
```

## Rules reminder
Never use the evaluation images to tune prompts or detection. Tune on your own photos only.
Cite Anthropic Claude (model name + date accessed) and OpenCV's Hough transform in the report.
