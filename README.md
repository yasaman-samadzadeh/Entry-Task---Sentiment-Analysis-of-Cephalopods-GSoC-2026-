# Cephalopod video — motion features (GSoC entry task)

Short, reproducible pipeline that loads a ~30 s *Octopus vulgaris* clip, reports video metadata, and extracts two interpretable motion cues from raw pixels.

## Sample data

Bundled under `data/octopus_sample.ogv` (or re-download with `python scripts/fetch_sample.py`).

- **Source:** [Moving Octopus Vulgaris 2005-01-14.ogv](https://commons.wikimedia.org/wiki/File:Moving_Octopus_Vulgaris_2005-01-14.ogv) — recorded by [MilesTeg](https://commons.wikimedia.org/wiki/User:MilesTeg) at Frankfurt Zoo (2005-01-14).
- **License:** [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/deed.en) (dual-licensed on Commons with GFDL — see file page for details).

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Requires a working OpenCV build that can decode Ogg Theora (the `opencv-python-headless` wheels on macOS/Linux usually do).

## Run

**Notebook (step-by-step):** open `cephalopod_behavior_analysis.ipynb`.

**Script (figures + console summary):**

```bash
python run_analysis.py --video data/octopus_sample.ogv --out-dir figures
```

Example metadata from the sample clip:

| Quantity | Value |
|----------|--------|
| Frame rate (reported) | 25 Hz |
| Resolution | 640 × 480 px |
| Duration | ~30.3 s |

## Implemented features

1. **Frame-to-frame motion magnitude** — convert consecutive frames to grayscale, take absolute difference, and record the **mean** intensity change (scaled to \([0,1]\)). Large values indicate faster pixel-level change (animal / camera / water motion).
2. **Extent of movement** — same difference map; fraction of pixels whose change exceeds a fixed grayscale threshold (`diff_threshold=18` in code). This tracks **how spatially widespread** motion is, not only how strong it is on average.

## Sample plot

![Feature time series and activity shading](figures/cephalopod_features.png)

The bottom panel smooths motion magnitude and shades intervals above the 65th percentile of the smoothed trace, to highlight **comparatively high vs low activity** segments (exploratory, not ground-truth labels).

## Short analysis (behavioral interpretation)

Mean absolute frame difference responds to any source of pixel change, so crests often coincide with bouts of arm crawling, jetting, or whole-body repositioning, while troughs suggest relative stillness or motion confined to a small image region. The “motion area” feature adds spatial context: a spike in average difference driven by a tiny flicker differs from one driven by large-scale arm extension across the field of view. Neither feature encodes affect or “sentiment”; they measure coarse kinematics and global appearance change, which are at best indirect proxies for internal state. Both are sensitive to lighting flicker, moving algae, bubbles, and handheld camera motion, and they ignore identity and body part structure, so confounding is high in uncontrolled tank footage. Chromatophore-driven texture change can register as motion even with little net translation. Adding **pose** (keypoints or segmentation of the mantle/arms) would tie dynamics to specific body parts; **audio** (tank noise, human presence, conspecifics) could contextualize apparent reactivity; and **multi-camera or depth** would help disambiguate egomotion from animal motion. Together, those modalities would support richer hypotheses while still demanding careful experimental design and labeling.

## Repository layout

| Path | Role |
|------|------|
| `behavior_features.py` | Video metadata + feature extraction |
| `run_analysis.py` | CLI, saves `figures/cephalopod_features.png` |
| `cephalopod_behavior_analysis.ipynb` | Interactive walkthrough |
| `scripts/fetch_sample.py` | Optional re-download of the Commons clip |
| `data/` | Sample video |

## License

Code in this repository: **MIT License** (see `LICENSE`).  
Sample video remains under the **Commons** license(s) described above; redistribute the video under those terms, not under MIT.
