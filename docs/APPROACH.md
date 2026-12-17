# Approach: how I built it, and what I tried first

Back to the [README](../README.md). Every number here is measured; the full record is in
[DECISION-LOG.md](DECISION-LOG.md).

## The problem

Keep **one chosen target** in a live video, even when it disappears for a while and comes back.
A normal multi-object tracker (ByteTrack) cannot do this: it only knows **where** boxes are, and
forgets a lost object after about a second. When the target returns, it gets a new ID.

## How I worked

1. **Measure before changing anything.** Every change has a "before" number.
2. **Change one thing at a time**, and keep it only if the numbers prove it helps.
3. **Choose on validation, test once.** Test sets were never used for a decision; the final
   drone test is guarded in code and refuses a second run.
4. **Test-first.** Each rule got a failing test before the code (700+ tests, CI on every PR).
5. **Write down what failed**, not only what worked.

## The design

```
video ─► detector ─► ByteTrack (Kalman filter + IDs) ─► my target layer ─► target box + state
```

The detector and ByteTrack are standard tools. The **target layer** is my own work: it decides
which ID is the target and takes it back when ByteTrack gives it a new ID.

- **Drone:** re-find by **motion** (where it was going), because a 10-pixel drone has no
  appearance to compare.
- **Face:** re-find by **looks** (a face embedding), because a person can come back anywhere.

---

## Drone detector: what I tried

| Step | What I tried | What I found | Decision |
|---|---|---|---|
| 1 | Looked at the data first (all 10,000 DUT images) | Drones are tiny (median 31 px); **85% of validation images have a near-identical training image** (the official split cuts through videos) | Also report a **clean** subset with no near-copies, and add outside datasets (Anti-UAV300, Halmstad) |
| 2 | Untrained models as a baseline | Tiny drones almost never found; birds and planes called "drone" in ~50% of frames | This is the "before" number |
| 3 | Fine-tuned **4 models**: YOLO nano @640, small @640, small @1280, RT-DETR-L | RT-DETR tied with small @1280 on tiny drones (0.921 vs 0.924), but with more false alarms and slower (10 vs 17 FPS on the Mac) | **YOLO26-small @1280**, chosen on validation only |
| 4 | Stage 1: trained on DUT only | Still called planes "drone" in 50% of frames | Not good enough |
| 5 | Stage 2: retrained the winner on DUT + Anti-UAV300 + Halmstad (11,431 images) | Birds / planes / helicopters: **0 / 0 / 1.5%** | Final model, tested once |
| — | Considered Cascade R-CNN (best in the dataset paper) | 10.7 FPS on a GPU, needs another toolchain | Rejected: too slow for live use |

## Drone tracking: what broke, and the fix I kept

I found each problem by watching hard clips (night, camera jumps, tiny drones) and checking
every frame against labels.

| Problem I saw | Fix | Evidence |
|---|---|---|
| While lost, the guess flew off in a straight line and left the drone behind | The guess **slows down** the longer the drone is lost | Night clip, together with the next fix: target kept 56% → 65% of frames |
| ByteTrack lost tiny drones: their boxes barely overlap from frame to frame | Match boxes by **centre distance**, not overlap | Fake 10 px wobbling drone: tracked 4/20 → 20/20 frames |
| The guess was right, but the detector missed the tiny dot | **Zoom** into the search circle while lost (tiny drones only) | Distant-drone clip: 22% → 45% |
| A "48" sign on a beach, and a large object, were taken as the target | Only take back something of **similar size** (½× to 2×) | "48" as target: 4 → 0 frames |
| After a camera jump the drone came back far outside the circle | If **exactly one** fitting drone is on screen, it is ours | Camera-jump clips: 27% → 78% and 34% → 81% |
| The lock could jump to a nearby drone | Drones seen **next to** ours are "rivals" and never taken | Guard for a rare case: 0 frames changed on 17 saved runs |

Then I tuned the settings with a **replay tool** that re-runs only the tracking rules on saved
detector boxes (identical to a real run on 4,980 of 4,980 frames, but seconds instead of minutes).

**Tried and rejected:**

- **Shorter give-up time** (30 instead of 60 frames): the bird clip got worse.
- **A whole-picture zoom scan** every 5th frame: ByteTrack drops a box that is not seen on the
  next frame, so the scan could never lock anything. Same scores without it, and faster.
- **A fix for a bird briefly taken as the target** (~0.4 s): it blocked the real drone for ~2 s.
  I kept the smaller problem and documented it.

## Face tracker: what I tried

| Problem | What I tried first | What I found | What I kept |
|---|---|---|---|
| A person who leaves comes back with a **new ID** | Made ByteTrack remember **10× longer** (30 → 300 frames) | **No change**: the lost box keeps sliding along its old speed and ends off-screen (x = 5,000-8,000 on a 1,920 px frame) | Position alone cannot re-find a person → re-find by **looks** |
| How to describe a face | **Eigenfaces**, built from scratch in NumPy as a baseline | Different people scored up to 0.94: it learns light and pose, not identity | **SFace** (pretrained): same person median 0.79, different people at most 0.34 |
| Comparing with one saved face | The first face seen | Only 0.30-0.41 for me later: that first frame was bad | A **gallery** of up to 30 views; outliers dropped → 0.76-0.89 |
| Strangers | Lock threshold 0.45 | A crowd clip pushed a stranger to 0.449 | **0.50**, plus "beat the runner-up by 0.10" and a 3-of-5 vote |
| Learning the wrong person | Store other people as "not the target" | After a return it stored **me** as 20 "other people" | Store negatives only while the target is visible in the same frame |
| **Look-alike (my brother)** | Clicked the target just before he left | Only 9 views learned; my brother scored up to the 0.50 line and was **taken** | No re-lock until the memory holds **15 views** (9 failed, 20-30 worked; 10-19 still to be tested) |
| Speed | YuNet on full 1080p | 5-6 FPS | Shrink to 640 px wide first → 15-23 FPS |

## Engineering

- **Web app:** FastAPI + plain HTML. The video loop runs in a worker thread and talks to the
  page through a lock-protected mailbox, the same one the desktop window uses, so the click
  logic is shared and tested.
- **Security review** found that any website in the same browser could control the local server;
  fixed by accepting only `127.0.0.1`/`localhost` and refusing cross-origin requests.
- **CI** caught a dependency that was installed by hand on my Mac but missing from the requirements.

## What I would do next

1. **Face:** record and test two people crossing, look-alikes and lighting changes; then a
   threshold sweep.
2. **Drone appearance check**, so a drone returning on the far side can be re-found.
3. **Camera motion compensation:** measure how the background moved and subtract it from the guess.
4. **Speed:** CoreML / TensorRT export.
