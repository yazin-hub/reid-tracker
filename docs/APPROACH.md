# How I built it, and what I tried first

Back to the [README](../README.md). All numbers here were measured. The full step-by-step record
is in [DECISION-LOG.md](DECISION-LOG.md).

## The problem

The goal is to follow one chosen target in a live video. The user selects a drone or a face with
a click, and the system keeps a box on it. The hard part is when the target leaves the picture and comes back.

Standard trackers like ByteTrack give every object an ID and use a Kalman filter to predict where
its box will be in the next frame. They only know positions, not what the object looks like, and they forget a lost
object after about a second. When the target comes back, it gets a new ID, and the tracker no
longer knows it is the same one.

## How I worked

I changed one thing at a time and only kept it if it actually helped. For the drone model
([training script](../drone_train.py), run on cloud GPUs by [modal_drone.py](../modal_drone.py)),
every choice was made on the validation set, and the test set was run once at the end. The
[final test](../modal_drone.py#L1242) refuses to run a second time, so I couldn't tune on it even
by accident. I wrote tests as I
went (over 700 now, and GitHub runs them on every pull request). I also kept notes on what didn't
work, which is most of what follows.

## The design

Each frame goes through the same steps:

```
video → detector → ByteTrack → target layer → box + status
```

The detector finds objects in each frame (YOLO for drones, YuNet for faces). ByteTrack links the
boxes from one frame to the next: a Kalman filter predicts where each box should be, the new
detections are matched to those predictions, and each object keeps the same ID while it is visible.

The target layer is the part I wrote. It remembers which ID is the target. That ID disappears when
the target leaves the frame, is hidden, or is missed by the detector for a while: ByteTrack then
drops the track and gives the object a new ID when it comes back. The target layer decides which
new detection is the target coming back.

The two parts re-find the target in different ways. A distant drone is only a few pixels, so there
is nothing to recognise; it is re-found by where it was heading. A face has enough detail to
recognise, and a person can come back anywhere in the frame, so it is re-found by how it looks.

## Drone detector

The base YOLO model (pretrained on COCO, never trained on drones) rarely found small drones, and it
called birds and planes "drones" in about half of the frames. So I fine-tuned it.

Before training I looked at the data (DUT Anti-UAV, 10,000 images). The drones are tiny: half of
them are under about 31 px wide. I also found that 85% of the validation images had an almost
identical image in the training set, because the official split cuts through the same videos.
Scores on those images would look better than they really are, so I also report a "clean" subset
without the near-copies, and I added two other datasets (Anti-UAV300 and Halmstad) as outside tests.

Code: [dataset_report.py](../dataset_report.py) checks the whole dataset (drone sizes, positions,
brightness, odd boxes, near-copies), [make_clean_lists.py](../make_clean_lists.py) writes the
clean lists, and [convert_voc.py](../convert_voc.py), [convert_antiuav.py](../convert_antiuav.py)
and [convert_halmstad.py](../convert_halmstad.py) turn each dataset's labels into YOLO format.

| Data | Training | Validation (all choices made here) | Final test (run once) |
|---|---|---|---|
| DUT Anti-UAV | stage 1 and 2 | DUT val + its clean subset | DUT test + its clean subset |
| Anti-UAV300 (colour videos) | stage 2 only | a few frames per clip, to decide when to stop training | Anti-UAV test videos |
| Halmstad (drones, birds, planes, helicopters) | stage 2 only | not used | Halmstad test clips: drones at medium and long distance, and clips with only a bird, plane or helicopter |

A heat map of the drone positions ([dataset_report.py](../dataset_report.py)) showed where drones
appear in the picture: the image is split into a 24×24 grid, the drone centres falling in each
cell are counted, and busier cells are drawn brighter. Most drones sat in the middle, because the
camera followed the drone. A model could learn "drones are in the middle", so it matters that
YOLO's mosaic augmentation (four images pasted into one) moves drones around during training.

Stage 1: I fine-tuned four models on the DUT training images (5,200), all starting from their COCO
weights: YOLO nano and YOLO small at 640 px input, YOLO small at 1280 px, and RT-DETR-L. Each one
trained on one NVIDIA L4 GPU (on Modal) for up to 60 epochs, stopping early if the validation score
did not improve for 20 epochs. Batch size was 16 (8 at 1280 px, to fit in GPU memory). RT-DETR's
training broke with the default optimizer (the loss became NaN), so it used AdamW with a learning rate of 0.0001, as in its
paper. I compared them on validation only. YOLO small at 1280 and RT-DETR found tiny drones equally
well (recall 0.924 and 0.921), but RT-DETR had more false alarms and ran at 10 FPS on the Mac,
against 17. I chose YOLO small at 1280.

Stage 2: trained on DUT alone, it still called planes drones in half of the frames, because DUT has
almost no birds or planes. So I trained the winner again from its COCO weights on DUT, Anti-UAV300
and Halmstad together (11,431 images, 1280 px, batch 8, 60 epochs). There is no validation set in stage 2, so the
number of epochs was taken from stage 1, where YOLO small at 1280 scored best at epoch 60. Batch 8
because a 1280 px image has 4× the pixels of a 640 px one, and 16 did not fit in the GPU's memory. Halmstad also has clips of birds, planes and helicopters with no drone in them.

The final test was run once, at the end. On the Halmstad clips that show only a bird, a plane or a
helicopter, the base model wrongly marked a drone in 54%, 50% and 62% of the frames. The final
model did so in 0%, 0% and 1.5%.

I did not train Cascade R-CNN, the best model in the DUT paper: the paper reports about 11 FPS
even on a GPU, too slow for live use. RT-DETR was my heavier, more accurate candidate instead.

## Drone tracking

With the detector working, the next job is to stay on the chosen drone. The tracking works like this:

- A drone only counts once it has been seen in 3 of the last 5 frames, so a one-frame false alarm
  is ignored. The system locks on the first such drone by itself, and the user can click another
  drone to switch.
- While the drone is visible, the target layer follows its ID and remembers its last positions and
  its speed.
- When the drone disappears, a circle is drawn where it is expected to be: its last position, moved
  along its speed. The circle starts at 30 px and grows every lost frame (by the drone's speed, at
  least 10 px), up to 200 px, because the longer it is gone, the less sure the guess is.
- If a drone of a similar size appears inside the circle, it is taken back as the target
  ("RE-ACQUIRED"), even though ByteTrack gave it a new ID.
- After 60 lost frames (about 2 seconds) it gives up, so it never holds on to a wrong guess, and
  locks on the next drone it sees.

To improve it, I watched the output videos of difficult clips (night, sudden camera movement, very
small drones), compared the frames with the labels where a clip had them, and fixed one problem at
a time.

| Problem | Fix | Result |
|---|---|---|
| When the drone was lost, the predicted position kept going in a straight line and overshot | Slow the prediction down the longer the drone is lost | Night clip (with the next fix): 56% → 65% of frames right |
| Tiny drones: their boxes barely overlap from one frame to the next, so ByteTrack lost them | Match boxes by the distance between their centres instead of overlap | Test with a fake 10 px drone: 4 → 20 of 20 frames |
| The prediction was right, but the detector missed the tiny drone | While lost, zoom into the search area and detect again (small drones only) | Distant-drone clip: 22% → 45% |
| A "48" sign on a beach and a large object were taken as the target | Only accept something of a similar size (half to double) | Sign taken as target: 4 → 0 frames |
| After a sudden camera move, the drone came back far from where it was expected | If exactly one drone of the right size is visible, it is ours | Camera-jump clips: 27% → 78% and 34% → 81% |
| The target could switch to a drone flying next to it | Drones seen next to ours are marked as other drones and never taken | Rare: changed 0 frames on 17 saved runs |

Things I tried and dropped:

- Giving up on a lost drone sooner (30 frames instead of 60) made the bird clip worse.
- In a clip of a bird attacking a drone, the drone dropped into trees and the bird was taken as
  the target for about 0.4 s. I tried a rule that never takes anything seen at the same time as
  our drone. It kept the bird out, but ByteTrack sometimes gives our own drone a second ID for a
  moment, so the rule also blocked the real drone for about 2 s. That was worse, so I removed the
  rule and kept the 0.4 s mistake as a known limitation.

## Face tracker

The face part uses the same design, but re-finds the person by how they look.

How two faces are compared ([embedder.py](../embedder.py)): YuNet finds the face and 5 points on
it (eyes, nose, mouth corners). The face is cut out, straightened using those points and resized
to 112×112 px. SFace, a neural network already trained on large face datasets, turns it into 128
numbers (an embedding), scaled so the list has a length of 1. Two faces are compared with cosine
similarity: multiply the 128 pairs of numbers and add the results. That gives a single number,
close to 1 for the same person and around 0 for different people.

I used SFace as it is, without fine-tuning, because there is very little face data I could use:
public face re-identification datasets are restricted (one I looked at, IndoorCrowd, blurs the
faces and forbids re-identification in its licence). So the face numbers come from my own clips
and a few free stock clips, which is a small test.

The memory ([gallery.py](../gallery.py)): when the target is selected, the system keeps up to 30
good views of it, at most one every 5 frames, only from clear crops (sharp, big enough, not
overlapping another face, not at the edge), and drops views that don't look like the rest. It also
keeps up to 20 views of other people: faces seen in the same frame as the target, so they are
certainly someone else. A face's score is its similarity to the target's views minus half its
similarity to the other people's views, so someone who stood next to the target is pulled down.

| Problem | First try | What happened | What I use now |
|---|---|---|---|
| A person who leaves comes back with a new ID | Let ByteTrack remember lost objects 10× longer (300 frames) | No change: the predicted box keeps moving and ends up far off-screen | Recognise the face instead of relying on position |
| How to compare faces | Eigenfaces ([baseline_eigenfaces.py](../baseline_eigenfaces.py)), the classic method from 1991: faces are shrunk to small grey images, PCA finds the 20 most common patterns in them, and each face is described by how much of each pattern it has | Two different people scored 0.94: the patterns mostly capture lighting and head angle, not who the person is | SFace. Same person: median 0.79. Different people: at most 0.34 |
| Strangers taken for the target | Accept at 0.45 similarity | A stranger in a crowd reached 0.449 | Require 0.50, a 0.10 lead over the next face, and 3 wins in the last 5 checks |
| Learning the wrong "other people" | Save every other face as "not the target" | After I left and came back with a new ID, it saved me as 20 "other people" | Only save other faces while the target is visible in the same frame |
| Speed | Face detection on full 1080p | 5-6 FPS | Shrink to 640 px wide first: 15-23 FPS |

## Other work

- Web app: FastAPI with plain HTML pages. The video runs in a background thread and sends frames to
  the page, and clicks come back the same way as in the desktop window, so both use the same,
  tested click code.
- A security review found that any other website open in the same browser could send commands to
  the local server. It now only accepts requests from localhost.

## Next steps

1. **Faces:** test people crossing, look-alikes and changing light, and tune the thresholds on more
   clips.

2. **Drone appearance check.** Today a lost drone is re-found only by where it was heading. A drone
   that comes back far outside the circle is missed, and a bird inside the circle can be taken.
   Ways to add appearance:
   - Simple: size is already checked (half to double); also compare the shape and colour of the
     crop with the target's last crops.
   - Better: train a small re-identification network for drones that turns a crop into an
     embedding, and reuse the face memory and scoring.

   Limits: two drones of the same model look identical, so appearance cannot tell them apart, and a
   distant drone is only 10-20 px, which is too little to recognise. The data needed: videos with
   several drones where each drone keeps the same identity label through the whole video,
   including when it leaves and comes back, with different drone models, distances, backgrounds
   and lighting. The datasets I used label where a drone is, not which drone it is.

3. **Moving camera.** The prediction is in screen pixels, so when the camera turns, the whole
   picture moves and the predicted position is wrong. The fix is camera motion compensation: find
   background points (corners, texture) in two frames, follow them with optical flow, estimate how
   the image moved (shift and rotation, ignoring points on moving objects with RANSAC), and move
   the prediction and the circle by the same amount. OpenCV has the building blocks, and trackers
   like BoT-SORT already do this. Limit: a plain blue sky has few background points to follow.

4. **Speed.** The detector now runs through PyTorch on the Mac's GPU at about 17 FPS. Exporting it
   to CoreML lets it run on Apple's Neural Engine; TensorRT does the same on NVIDIA hardware, for
   example a Jetson on a drone or a ground station. Both optimise the network for that chip, often
   with 16-bit numbers instead of 32-bit, so each frame takes less time and the FPS goes up. The
   model and its training stay the same (Ultralytics exports with one command). To check: the
   exported model must give the same detections on the validation set, and the speed gain must
   be measured on the real device.
