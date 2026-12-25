<img src="assets/safe_ride_vision_logo.png" alt="SafeRide Vision logo" width="120">

# SafeRide Vision

**Theme 02: Protecting Two-Wheeler Riders and Pedestrians** · Road Safety Hackathon 2027

SafeRide Vision checks a road video from one fixed camera. It finds two-wheeler riders and people on the road, then suggests low-cost safety actions for a road engineer to confirm.

- Demo video: [Watch in the browser](https://cdn.jsdelivr.net/gh/omshiva24/SafeRide_Vision_Repo@main/submission/SafeRide_Vision_Demo_Video.mp4) (1 min 52 s)
- Pitch deck: [Read the PDF](submission/SafeRide_Vision_Pitch_Deck.pdf) or [download the PowerPoint file](https://github.com/omshiva24/SafeRide_Vision_Repo/raw/main/submission/SafeRide_Vision_Pitch_Deck.pptx)
- Idea submission: [Read the PDF](submission/SafeRide_Vision_Idea_Submission.pdf)

[![Watch the demo video](assets/demo_video.jpg)](https://cdn.jsdelivr.net/gh/omshiva24/SafeRide_Vision_Repo@main/submission/SafeRide_Vision_Demo_Video.mp4)

*Click the picture to watch the demo video. Frame: AI City Challenge (research use).*

![Report made by the tool for the sample junction](assets/sample_report.png)

*Top part of the real report for the sample frames in this repository (Bandung, Indonesia). Wrong and missed detections are listed under [Results](#results).*

## Contents

[Theme and problem](#theme-and-problem) · [Solution](#solution-overview) · [Run it](#run-it-python-39) · [How it works](#how-it-works) · [Results](#results) · [Where it fails](#where-it-fails) · [Cost](#cost) · [Data and credits](#data-and-credits) · [Team](#team)

## Theme and problem

Two-wheeler occupants (46.2%) and pedestrians (20.6%) made up two-thirds of road deaths in India in 2024 (MoRTH). Many road cameras are used for fines. We use the same footage to help decide where a crossing, a light or an engineer's visit is needed.

The need is clear: of 16,542 black spots on National Highways, long-term fixes were completed at 6,649 and 4,077 were judged not to need one. That leaves about 5,816 (35%) still needing a long-term fix (ministry data reported in April 2026).

## Solution overview

The user gives a video from one fixed camera. The tool returns a one-page report with a risk index and suggested actions for that place.

- **Who uses it:** municipal or campus road engineers, with traffic police.
- **Who it protects:** two-wheeler riders and pedestrians.
- **Current stage:** working prototype. It has not been tested at a new camera location yet.
- **After a pilot:** one trained person, a normal computer and video from existing cameras.

## Run it (Python 3.9+)

These steps use the sample frames in this repository, so you can try everything without your own video. On Windows, type `python` instead of `python3`.

**Step 1. Download, install and test**

```bash
git clone https://github.com/omshiva24/SafeRide_Vision_Repo.git
cd SafeRide_Vision_Repo
pip install -r requirements.txt
python3 run_demo.py --self-test
```

The first run downloads `yolov8n.pt` (6 MB). You should see `SELF-TEST PASSED`.

![Step 1: the self-test has passed](assets/steps/1_self_test.png)

**Step 2. Choose a picture or video**

Open `tools/mark_zone.html` in a browser. Click the file button and choose a picture from `samples/images`.

<img src="assets/steps/2_choose_picture.jpg" alt="Step 2: a sample picture is open in the marking page" width="640">

**Step 3. Mark the road**

Click the corners of the road, in order. Leave out the footpath.

<img src="assets/steps/3_mark_road.jpg" alt="Step 3: the road area is marked in yellow" width="560">

**Step 4. Tick what is already there and save**

Tick features such as a zebra crossing or a traffic signal. This sample place has none, so nothing is ticked. Click **Save site.json**, then move the file into the project folder.

<img src="assets/steps/4_save.jpg" alt="Step 4: the settings are saved as site.json" width="640">

**Step 5. Run the check**

```bash
python3 run_demo.py --input samples/images --site site.json
```

![Step 5: the check has finished and shows the risk index and suggested action](assets/steps/5_run.png)

**Step 6. Read the report**

Open `results/report.html` in a browser.

<img src="assets/steps/6_report.jpg" alt="Step 6: the site report" width="760">

Some boxes are wrong or missing in this blurry footage. See [Results](#results).

**Use your own video**

Choose your video in step 2, then run `python3 run_demo.py --input my_clip.mp4 --site site.json`. One frame is checked every 0.5 seconds (change it with `--every`). The marked video is saved as `results/annotated.mp4`.

To skip the marking steps, use the ready-made file: `--site samples/site.json`.

**Repeat the demo video**

The demo clips are made from the AI City Challenge dataset. Its licence does not allow us to include them, so download the dataset (link below), then run:

```bash
python3 make_demo_clip.py --dataset datasets/ai_city
python3 run_demo.py --input demo/junction.mp4 --site samples/demo_junction.json
python3 run_demo.py --input demo/riders.mp4 --site samples/demo_riders.json
python3 run_demo.py --input demo/fog.mp4 --site samples/demo_fog.json
python3 run_demo.py --input demo/blur.png --site samples/demo_fog.json
```

## How it works

1. **Image check (OpenCV):** blurry, blank or very dark frames are left out of the counts and listed for a person to check.
2. **Two YOLOv8n models:** our fine-tuned model finds a rider together with the two-wheeler. The pretrained model finds people.
3. **Road rule:** a person who is not a rider and whose feet are inside the marked road area is counted as "on the road".
4. **Site report:** all frames of one place give a risk index (0-100) and suggested actions. Features already there are not suggested again.

The index is `80 x (share of frames with people on the road / 50%) + 20 x (share of dark frames / 50%)`, with each part capped. These weights are our own assumptions. The index does not predict crashes.

## What is in this repository

| Path | What it is |
|---|---|
| `run_demo.py` | Main program: checks a video, image or folder and writes the report |
| `saferide/` | Image check, detection, risk rules and report code |
| `tools/mark_zone.html` | Page for marking the road area |
| `models/` | Our trained rider model |
| `samples/` | 40 sample frames and site settings |
| `evaluate_rider.py`, `evaluate_pedestrian.py` | Repeat our test results |
| `make_demo_clip.py` | Remakes the demo video clips from the dataset |
| `notebooks/` | Training notebook for the rider model |
| `experiments/` | Tests that did not work, kept for honesty |
| `submission/` | Idea submission (PDF), pitch deck and demo video |

## Results

**Rider model** (Indian traffic cameras, AI City Challenge images)

| Split | Images | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|
| **Test** | 778 (2,153 riders) | **0.811** | **0.716** | **0.778** | **0.458** |
| Validation | 842 (2,611 riders) | 0.832 | 0.757 | 0.848 | 0.480 |

No video is in more than one split. However, all 19 test videos come from camera locations that also appear in training. **The result is for new videos from known cameras, not for new places.**

**Pedestrian on road** (one junction in Bandung, Indonesia, very compressed video, 80 frames)

| True pedestrians | Found | Wrong alerts | Precision | Recall |
|---|---|---|---|---|
| 38 | 12 | 2 | 0.86 | 0.32 |

Most alerts were right, but the tool missed two out of three people in this poor footage. Its counts should be read as a minimum. The rule was adjusted on these same frames, and it has not been measured on Indian data.

**Repeat these results**

```bash
python3 evaluate_rider.py --dataset datasets/ai_city
python3 evaluate_pedestrian.py --dataset datasets/cctv
python3 -m pytest -q
```

Training: `notebooks/train_rider_model.ipynb` (Google Colab, T4 GPU).

## Where it fails

- **Blurry or compressed video:** many pedestrians are missed.
- **Night:** some cameras brighten the picture by themselves, so the tool may not notice that a place is dark. Tick "This place is dark at night" in the zone tool.
- **Counts are frames, not different people.** One person standing on the road for a minute is counted in many frames. This can include traffic police and road workers.
- **Cyclists** can be counted as pedestrians if the bicycle is not detected.
- **Triple riding is an experiment only** (`--show-triple`). It flagged 4 of 136 pictures with three or more riders, and 0 of 231 other pictures. It is not used in the index.
- **Rain at night** has not been tested.

## What did not work

- Helmet model trained on 137 images: mAP@50 fell to 0.000, so it is not included.
- OpenCV HOG person detection: 3.7% recall. Helmet crops with HOG and colour: 60%, the same as always guessing the larger class.
- First rider run: 0.963 mAP@50, but frames of the same videos were in training and validation. We do not use that figure.

The code for these is in `experiments/`.

## Cost

| Item | Cost |
|---|---|
| Software | Rs 0 (open source, AGPL-3.0) |
| Camera | Existing CCTV, or a phone kept still |
| Computer | Runs on a normal CPU; no GPU needed to check videos |
| Zebra crossing with rumble strips | Rs 18,000 - 35,000 per junction (our estimate) |
| Street light and solar studs | Rs 12,000 - 28,000 per crossing (our estimate) |

The last two are our planning estimates and need a local quotation.

## Privacy

Videos are checked on your own computer. The tool does not recognise faces or read number plates. Blur faces and number plates before you share any output.

## Data and credits

- **Rider model:** AI City Challenge images, through this [Roboflow export](https://universe.roboflow.com/thesis-dataset-dxaoy/ai-city-challenge/dataset/2), which is listed there as CC BY 4.0. The original organisers allow **research use only, not commercial use**, so we follow the stricter rule and do not include the images here. The model must be retrained on other data before any commercial use.
- **Sample frames and pedestrian test:** [Riders without Helmet (CCTV) v2](https://universe.roboflow.com/bismillah-ta-kq8wo/riders-without-helmet-cctv/dataset/2), CC BY 4.0.
- **Triple-riding test only:** [3-person detection on 2-wheeler v11](https://universe.roboflow.com/machine-learning-project-3boqj/3-person-detection-on-2-wheeler/dataset/11) (listed as CC BY 4.0) and [bikers with and without helmet v1](https://universe.roboflow.com/sayed-ahmed-ashik/bikers-with-and-without-helmet/dataset/1) (listed as Public Domain). Some pictures have stock-photo watermarks, so none are included here.
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0), OpenCV, NumPy.
- MoRTH, *Road Accidents in India 2024*; [data.gov.in](https://www.data.gov.in/search?title=road%20safety&sortby=_score), *State/UT-wise Number of Identified Road Accident Black Spots on NHs Rectified* (as on 1 April 2026). All-India black-spot figures: ministry data reported by [Deccan Chronicle](https://www.deccanchronicle.com/southern-states/telangana/1535-black-spots-identified-on-national-highways-in-telangana-1948789), 6 April 2026.

## Team

- **P Om Shiva:** computer vision and YOLOv8 integration
- **Chintha Hasa Sri:** risk rules, data and demo

M.Tech CSE (2nd year), Pondicherry University, Puducherry.

Licence: AGPL-3.0 (see `LICENSE`).
