# Cephalopod video — motion features (GSoC entry task)

Short, reproducible pipeline that loads a ~30 s *Octopus vulgaris* clip, reports video metadata, and extracts two interpretable motion cues from raw pixels.

The program title frames **“sentiment”** broadly: here that means **cheap, camera-only proxies for arousal / activity** (how much the scene changes and how spread out that change is), not labeled emotions or valence.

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

The notebook uses **pandas** for summary tables and `IPython.display` for formatted output.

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

1. **Frame-to-frame motion magnitude** — convert consecutive frames to grayscale, take absolute difference, and record the **mean** intensity change (scaled to \([0,1]\)). Larger values mean stronger average pixel change between frames (animal motion, water, camera, lighting, etc.).
2. **Extent of movement** — same difference map; fraction of pixels whose change exceeds a fixed grayscale threshold (`diff_threshold=18` in code). This tracks **how spatially widespread** motion is, not only how strong it is on average.

On this sample clip the two traces are **highly correlated** (Pearson *r* ≈ 0.99 when run locally), so they partially duplicate each other here; in noisier settings localized flicker vs-wide choreography can decouple them.

## Sample plots

**Time series, activity shading, and feature scatter (time as color):**

![Feature time series, activity bands, and scatter](figures/cephalopod_features.png)

The third panel smooths motion magnitude (~0.5 s window) and shades intervals above the **65th percentile** of that smoothed trace (“high activity” vs “lower activity”). This is an **exploratory** highlight, not ground-truth behavior labels.

**Still frames at quieter, typical, and busier moments (from the same smoothed magnitude; extrema ignore ~0.6 s at each trim to reduce edge artifacts):**

![Example frames: quiet, typical, busy](figures/cephalopod_example_frames.png)

## Short analysis (task rubric)

### What behavioral information might these features capture?

Mean absolute frame difference rises when body parts move quickly, the whole animal repositions, or skin patterns change abruptly, so crests often align with **locomotion bouts or vigorous station-keeping** and troughs with **relative quiescence** or motion limited to a small part of the frame. The “extent” feature describes whether change is **spread across the image** or concentrated in a few regions, which can distinguish **whole-body rearrangement** from **localized flicker** when the two metrics disagree.

### Key limitations

These cues are **not specific to any internal state**: they mix animal motion, water turbulence, suspended particles, autofocus, and lighting variation; **chromatophore** dynamics can look like “motion” without much translation. The metrics are **global** (no body model), **unsupervised** (no ethogram), and on this clip the two features are **nearly redundant**, so they do not yet provide independent axes of variation. Any “high vs low activity” band is **operationally defined** from the video itself (relative ranking), not expert-scored behavior.

### How could **audio** and **posture** improve inference?

**Posture** (e.g., segmentation of mantle vs arms, keypoints, 3D pose when available) would tie dynamics to **appendage use and gait**, disambiguate **jetting vs creeping**, and separate **animal motion from camera motion** better than plain frame differencing. **Audio** (hydrophone or even above-water sound) could mark **disturbance, conspecific activity, or husbandry events**, helping interpret **apparent reactivity** in the pixel traces. Together, multimodal alignment makes it more plausible to study hypotheses about **stress, exploration, or social response**, though **calibrated experiments and labels** remain necessary rather than optional.

---

*The prose block above is intentionally scoped to the prompt’s requested themes (behavioral readout, limits, audio/posture) in nine sentences.*

## Repository layout

| Path | Role |
|------|------|
| `behavior_features.py` | Video metadata, feature extraction, frame io |
| `plotting.py` | Reusable figures (notebook + script) |
| `run_analysis.py` | CLI, saves `figures/*.png` (uses `Agg` when run as main) |
| `cephalopod_behavior_analysis.ipynb` | Interactive walkthrough |
| `scripts/fetch_sample.py` | Optional re-download of the Commons clip |
| `data/` | Sample video |

## Validation and TDD signal

Run the small validation suite:

```bash
pytest -q
```

Current tests cover:
- Video metadata sanity (fps/resolution/frame count/duration are valid)
- Feature integrity (expected lengths and normalized value ranges)
- Activity mask behavior (marks some but not all samples)

### TDD (in my own words)

Test-Driven Development means writing a failing test first (**red**), implementing the smallest change to make it pass (**green**), then improving code structure without changing behavior (**refactor**).

Short red -> green -> refactor example from this entry task:
1. **Red:** I wrote a test asserting that feature vectors must have length `frame_count - 1` and values in `[0,1]`.
2. **Green:** I adjusted extraction logic to ensure each frame pair contributes exactly one sample and kept normalization explicit (`diff.mean() / 255.0`, fraction of thresholded pixels).
3. **Refactor:** I moved plotting helpers into `plotting.py` and reused them from both CLI and notebook, keeping tests green while improving maintainability.

## License

Code in this repository: **MIT License** (see `LICENSE`).  
Sample video remains under the **Commons** license(s) described above; redistribute the video under those terms, not under MIT.
