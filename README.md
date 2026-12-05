# laundry-bot

Simulated "arms on wheels" that fold laundry, guided by one ceiling camera.

![towel](output/after_towel.png) ![shirt](output/after_shirt.png) ![pants](output/after_pants.png)

Two mobile robots and a towel on the floor. The ceiling camera locates
everything; a director program plans the fold and steers every robot in a
closed loop. It folds a towel in half twice, a T-shirt with the standard
retail fold (left side in, right side in, hem to collar), and trousers (leg
over leg, hems to waist, in half again).

## Principles

1. **Single-arm robots only** - more capability comes from more single-arm
   robots cooperating, never from a two-armed robot.
2. **Cheap hardware, hard problems solved in software** (including AI).
3. **Taking time is fine** - it's for the home, so a slow load is OK: move
   slowly, look again, test a grasp before committing, undo and retry.

## Run it

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python scripts/run_fold_demo.py                   # towel, ~5 min, writes output/fold_demo_towel.mp4
python scripts/run_fold_demo.py --garment shirt   # T-shirt, ~10 min
python scripts/run_fold_demo.py --garment pants   # trousers, ~10 min
python scripts/run_fold_demo.py --fast       # no cloth self-collision, ~3x faster
python scripts/run_fold_demo.py --seed 4     # different towel pose / wheel slip
python -m pytest tests
```

On a headless Linux machine you need an OpenGL backend, e.g.
`sudo apt install libosmesa6` (MuJoCo then renders with `MUJOCO_GL=osmesa`, the default here).

## Running on rented GPUs (RunPod)

```bash
python scripts/cloud/runpod_launch.py run gpu_check            # cheap GPU, checks everything works
python scripts/cloud/runpod_launch.py run <job> --gpus batch   # RTX 5090 / 4090 class
python scripts/cloud/runpod_launch.py status                   # list our machines
python scripts/cloud/runpod_launch.py cleanup                  # delete all our machines
```

- **Image** (`docker/sim.Dockerfile`): software only (CUDA 12.8, MuJoCo, Newton,
  Warp...), built by GitHub Actions into `ghcr.io/shachar-roth/laundry-bot-sim`.
  Each run downloads the code at your current (pushed) commit.
- **Jobs** are scripts in `scripts/cloud/jobs/`; results go to the private
  Hugging Face dataset `Shachar-roth/laundry-bot-runs` under `runs/<run id>/`
  and are downloaded to `output/cloud/<run id>/`.
- **Machines never outlive their job:** the launcher always deletes the
  machine (success, failure, timeout, Ctrl-C), the machine tries to delete
  itself when done, and every launch first deletes leftovers.
- **Try a package change without rebuilding**: `--pip "newton==1.9.0"` installs
  it on the machine at start. Rebuild the image once it works (~2 min on GitHub).

- **Start-up is fast:** the image ships Newton's GPU code pre-compiled for
  RTX 30/40/50 generations, and machines share the rest through
  `warp-cache/` in the results dataset (GPU code only; CPU code is tuned to
  each processor). Simulator set-up on a fresh machine: ~85 s -> ~6.5 s.
  GPU code must ask Warp for CUBIN (`wp.config.cuda_output = "cubin"`).

First GPU results (RTX 4000 Ada, $0.28/h, 2026-11-29), a pile of three
towel-sized cloths with real cloth-on-cloth contact:

| | computing time per simulated second, per pile |
|---|---|
| MuJoCo, CPU (this repo's pile, which had to switch contact off) | ~550 s |
| Newton, CPU | 28 s |
| Newton, GPU, 1 pile | 0.9 s |
| Newton, GPU, 64 piles side by side | 0.10 s |

GPU rendering of the 1920x1440 camera: 5 ms per frame (CPU: ~120 ms).

- **Secrets** live in RunPod's settings, never in the code: `github_token`
  (read this repository) and `laundry-bot-runs-token` (write the results dataset).
- **Many sims per GPU need NVIDIA MPS** (on by default in every job). Each sim
  is its own process with small GPU kernels, and without MPS the GPU runs one
  process at a time: 8 sims on an RTX A4500 got 0.79 simulated s per wall s in
  total, barely more than 1 sim alone (0.65); with MPS 3.5, and 4.5 for 16 sims
  on 5 CPU cores (`parallel_bench` job). A faster GPU doesn't help (kernels too
  small); pass `--workers auto` to size sims to the machine's cores, RAM and GPU memory
  (at most 16, keeping 2 GB of GPU memory free: 20 sims filling a 24 GB RTX 4090 ran ~4x
  slower per machine than 13 on a $0.24/h RTX 2000 Ada). Cheap cards give the most per
  dollar, so the launcher refuses machines over `--max-hourly` (default $0.50).
- **Prepaid balance.** When the RunPod balance hits zero, RunPod deletes every
  machine at once (this cost 8 machines' work on 2026-11-30). The launcher now
  refuses to start a machine the balance can't cover for its `--max-minutes`
  (with N launches at once, check N times that yourself). Machines upload
  partial results every 15 min, so a killed run still leaves the finished
  part (no `DONE.json`).

## How it is organised

```
laundrybot/
  interfaces.py   Camera + RobotDriver: the only things the brain talks to
  director.py     the brain: perception loop, fold planning, path planning, motion
  perception.py   camera self-calibration, robot tracking, towel detection (OpenCV)
  kinematics.py   arm inverse kinematics
  geometry.py     robot dimensions (shared by sim and brain)
  viz.py          draws the brain's beliefs over the camera image
  sim/garments.py towel, T-shirt and trousers cloth meshes
  sim/scene.py    builds the MuJoCo world (cloth, robots, markers, cameras)
  sim/world.py    simulated Camera + RobotDriver (with wheel slip)
scripts/run_fold_demo.py
tests/
```

**The key design rule:** `director.py` never reads simulator state. It only gets
camera images and sends velocity / joint / gripper commands through
`interfaces.py`. To run on hardware you write a `RobotDriver` for a real robot
(e.g. LeKiwi base + SO-101 arm via Hugging Face LeRobot) and a `Camera` for a
real webcam; the director stays the same.

### What happens in a fold

1. **Calibrate:** solve the camera's pose from 4 ArUco markers on the floor
   (0.15 px reprojection error). No measuring where the camera hangs.
2. **Track:** each robot has a marker on its back; position ~1 mm, heading ~0.4°.
3. **See the towel:** colour segmentation, then its outline and four corners.
4. **Plan:** fold across the long side, toward the middle of the room (keeps
   everything in camera view). One robot per side, each takes one corner.
5. **Drive:** shortest path around the towel, closed-loop on the camera. The
   simulated wheels slip ±8% and drift sideways, so driving blind would miss.
6. **Grasp:** turn to face the corner, lower, pinch, lift; check the gripper
   is actually holding.
7. **Fold:** both robots drive in lock-step while lifting the edge in an arc,
   fine-position, lower, release, back off. On a failed grasp, let go and re-plan.
8. Repeat.

Every fold is the same primitive: *grab these points, lay them there*. A
planner turns what the camera sees into those points; `plan_fold` then works
out where each robot must stand so its base stays off the cloth while it
carries, and which robot takes which point.

### The shirt

The shirt can lie in any orientation, so the director first works out its own
frame from the silhouette: the shape's principal axes, the one the outline is
mirror-symmetric about, and the wider end (sleeves) = collar. Then it finds
sleeve tips and hem corners (within ~1.5 cm in tests). The fold lines sit far
enough from the centre that each folded sleeve stays inside the opposite fold
line, so the second side folds cleanly over the first.

### The pants

Same silhouette trick, but "which end is the top" needs a different rule:
trousers with splayed legs are *widest at the hems*, so instead the waist is
the end where the centre line runs through fabric (the other end has the gap
between the legs). Fold 1 grabs the left waist corner and left outer hem and
mirrors them across the centre line; folds 2 and 3 grab the two bottom
corners and lay them on the top edge.

### A pile of three garments (unpiling)

```bash
python scripts/run_unpile_demo.py --seed 0     # ~12 min, writes output/unpile_demo.mp4
```

A towel, a shirt and pants are dropped onto a crumpled pile (an invisible
"hand" lifts each by a random point and lets go). The robots then, for each
item, most-visible (= probably top-most) first:

1. **Drag it out**: grab its visible edge nearest a free spot, lift a little,
   reverse to that spot. Works every time so far.
2. **Spread it**: grab two far-apart points, lift, one robot holds still while
   the other backs away until the still one *feels* the pull (that means the
   fabric between them is tight - dragging over the floor isn't felt by the
   still robot), then sweep sideways while lowering, let go; repeat while the
   flat area keeps growing.

Result (seed 0), fraction of each garment's fully-flat area it covers:

| | in the pile | after |
|---|---|---|
| towel | 24% | 35% |
| shirt | 40% | 29% |
| pants | 34% | 53% |

Separating works; **flattening is weak**. Grabbing the two farthest-apart
points of a crumpled shirt (a sleeve and the opposite hem corner) twists it
into a rope. Spreading well needs to grab two *neighbouring corners of one
edge* - i.e. knowing what the item is and where its corners are, even while
it's crumpled. That is the next problem.

New realism the pile needed:

- **Touch**: the fingertip lowers until it touches fabric, then pinches only
  the top layer. **Tension**: the gripper reports how hard the cloth pulls
  (real servos report their load).
- **Marker on a mast**: a 90° lens sees robots near the edge from the side, so
  their raised arm would hide a marker on the base. The work area is fitted to
  what the camera sees at mast height.
- **Simplification**: garments don't collide with each other or themselves
  (that costs ~500 s of CPU per simulated second here). Each rests at its own
  height by drop order, so the camera still sees who is on top - but dragging
  one item never disturbs the others. Real garment-on-garment contact needs a
  GPU simulator. Items are told apart by colour (stand-in for a learned
  instance-segmentation model).

### Phase 1: the pile on Newton (GPU, real cloth-on-cloth contact)

```bash
python scripts/cloud/runpod_launch.py run newton_pile       # 12 variants side by side, ~3 min, ~$0.01
```

Same garments, held points, drop order and timing as the MuJoCo pile, but the
garments really rest on each other. Round 1 showed Newton's default cloth
stretches like rubber (a held point pulls out a long spike); round 2 swept the
realistic range. Chosen default: stretch stiffness 1e4, bending 1e-2, floor
contact 1e4 - fabric stays within ~0.5% of its rest shape, nothing sinks into
the floor. Stiffer cloth (1e5) pushes points up to 2 cm through the floor.
Results land in `output/cloud/<run>/comparison.png`.

### Spreading a crumpled garment flat (strategies compared on the GPU)

```bash
python scripts/cloud/runpod_launch.py run spread_eval --args "--seeds 0 1 2 3 4 --workers 8" --max-minutes 150   # ~75 min, ~$0.36
```

Each trial crumples one garment (Newton cloth, dropped from a random point),
then two robots try to spread it flat; "flat" = floor area covered / area
laid out perfectly. Both strategies start from the same crumple.

- **diagonal** (old): grab two far-apart points and pull apart. Pulling the
  fabric taut turns it into a rope, and laying it down often undoes the gain.
- **edge**: find two neighbouring corners of one edge (outline
  from the ceiling camera, corner confirmed by the wrist camera), lift,
  pull the edge straight, then both robots back away together so the rest of
  the fabric unrolls behind it, toward where the garment belongs.

| strategy | towel | shirt | pants | all (15 trials) |
|---|---|---|---|---|
| start | 0.25 | 0.22 | 0.31 | 0.26 |
| diagonal, final | 0.37 | 0.27 | 0.46 | 0.37 |
| **edge, final** | **0.78** | **0.46** | **0.54** | **0.59** |

Edge finished higher on 13 of 15 garments. Towels get close to flat (up to
0.97); shirts and pants are still only about half flat: sleeves and legs stay
folded under, which an outline seen from above can't reveal.

### Learning which edge to grab (side-by-side trials)

Before choosing, the wrist cameras survey the garment from above and build a
1 cm height map (`HeightMap`, `laundrybot/spreading.py`): fabric higher than
one layer means something is folded under. Every candidate edge gets numbers
(outline shape + heights around it) and an edge-aligned image patch.

Comparing edges across normal trials doesn't work: how crumpled the garment
already is swamps the effect of the choice. So `scripts/spread_branch.py`
saves the cloth state and tries **6 different edges from the very same
state**, one spread each, plus the hand-written pick a second time to measure
the sim's noise:

```bash
python scripts/cloud/runpod_launch.py run spread_branch --args "--seed-range 40 42 --picks 0 1 2 3 4 5 0 --rollout 2" --max-minutes 230   # ~3 h, ~$0.75 per machine
python scripts/train_edge_scorer.py output/cloud/*-spread_branch                     # ridge on the numbers
python scripts/train_edge_net.py --branches output/cloud/*-spread_branch --replays output/cloud/*-replay_decisions   # small CNN on the patches
```

Data: 108 garments (seeds 40-75), 334 states (the crumple + after 1 and 2
spreads), ~2,300 spreads, ~$9 on 12 rented GPUs. Gain = increase in flat
fraction from one spread. Scored on garments the models never saw
(cross-validated by garment):

| how the edge is chosen | gain per spread |
|---|---|
| average edge | +0.071 |
| hand-written score (`edge`) | +0.081 |
| small CNN on the image patches | +0.082 |
| **ridge on the numbers** (`edge-learned`) | **+0.087** |
| best of the 6 edges tried (needs hindsight) | +0.155 |

- The sim is repeatable (the same edge twice differs by ~0.02), so the gap to
  the best edge is real, but a single look from above barely predicts it.
- Ridge beats the hand rule on every fold split tried (+0.004 to +0.008), but
  every 95% interval includes 0 offline; the closed-loop test below settles it.
  Towels and pants gain most offline; shirts not at all.
- The CNN went from clearly worse (+0.065 with half the data) to a tie, so
  more data helps it. It isn't saved yet.
- On a very crumpled garment (most states are under half flat) nearly all of
  it is thicker than one layer, so the height map shows little difference
  between one edge and another.

### Testing an edge before committing to it (`edge-probe`)

A look from above barely predicts how well an edge will spread, so the robots
test it: grab the edge, lift ~10 cm, pull it straight, then measure (how far it
pulled before going taut, how much the wrist motors strain, how much the
outline and the height map changed - `probe_features`, `laundrybot/spreading.py`).
A second ridge model predicts the spread from those numbers plus the look from
above. Policy: test edges in the learned order, commit to one predicted clearly
good, else after 3 tests lay the last one down and go back to the best. No new
hardware: the same cameras and the arm's own motor readings.

```bash
python scripts/cloud/runpod_launch.py run spread_branch --args "--seed-range 76 81 --picks 0 1 2 3 4 5 0 --rollout 2 --workers auto" --max-minutes 180   # ~75 min, ~$0.35 per machine
python scripts/train_probe_scorer.py output/cloud/<the probe runs>      # writes laundrybot/models/probe_scorer.json
```

Data: 108 new garments (seeds 76-111), 1,729 tested edges, ~$2 on 6 GPUs.
Offline on held-out garments, gain per spread: hand rule +0.072, learned look
+0.091, **test 3 then commit +0.098**, best of the 6 with hindsight +0.160.

**Closed loop** - the real test, since testing an edge does move the cloth.
169 fresh crumples (seeds 200-269, towel / shirt / pants), each spread by all
three strategies from the same start, up to 6 spreads:

```bash
python scripts/cloud/runpod_launch.py run spread_eval --args "--seed-range 200 209 --strategies edge edge-learned edge-probe --workers auto --max-time 1500" --max-minutes 300   # ~2-4 h, ~$0.5-1 per machine
python scripts/compare_spread.py output/cloud/<the eval runs>
```

| strategy | final flat (mean) | vs hand rule (95% CI) | better / worse | sim time |
|---|---|---|---|---|
| hand rule (`edge`) | 0.585 | - | - | 169 s |
| **learned look (`edge-learned`, now the default)** | **0.642** | **+0.057 (+0.022 .. +0.093)** | 90 / 72 | 238 s |
| test then commit (`edge-probe`) | 0.649 | +0.064 (+0.028 .. +0.099) | 101 / 63 | 729 s |

- The learned pick is a real win in closed loop (larger than offline
  suggested), so `edge-learned` is now the default.
- Testing edges adds only **+0.007 (-0.026 .. +0.041)** on top of the learned
  pick, for 3x the time (13 edges tested per garment): no proven gain, so it
  stays opt-in. Per item it helps shirts (+0.118 vs +0.096 over the hand rule)
  and pants (+0.032 vs +0.019) and is slightly worse on towels (+0.046 vs +0.057);
  none of these per-item gaps is significant.
- The offline estimate of what probing adds (+0.007) matched closed loop
  exactly, so the offline branch test is a trustworthy cheap filter.
- Next ideas for the probe: shake or lift higher to see what's folded under
  (a 10 cm lift barely moves a sleeve folded beneath); learn from the probe's
  camera images rather than a few numbers.

### Is it fully laid out? Checking against the flat shape, and fixing it with a rod

Each garment's flat shape is known (`laundrybot/garment_profiles.py`; at home
every garment is registered once anyway, to sort by person).
`laundrybot/garment_check.py` fits that shape onto the ceiling camera's outline
(every rotation and position, scored by overlap and by visible edges lying on
the garment's hems) and names what's not covered - "left sleeve", "right leg
(lower)", "top right corner" - with the fold line it hangs from.

- **The recognition works.** On clean synthetic folds it names the right part
  and direction every time (`tests/test_garment_check.py`); on 90 real
  simulator states its estimate of how much is laid out tracks the true
  flatness (r = 0.92, ~5 points off on average). Weak on pants whose legs lie at
  an angle (a rigid shape can't bend at the crotch): those are skipped.
- **Turning it into an unfolding step:** three tries with the gripper failed:
  1. Grab every layer at the fold line and pull outward: physically can't work
     (the fold can't roll past the gripper; taut after 2-3 cm every time).
  2. Turn the page: pinch the top layer where the doubled fabric ends and carry
     it over the fold while the other robot holds the fold line. It rarely got
     to run (free edge out of reach, no room) and once dragged a towel into a
     strip (-0.25).
  3. Prefer the learned edge whose spread pulls toward the missing part:
     offline on 294 branch states this is *worse* (within-state rank
     correlation with the real gain -0.09).

#### The rod: a second tool for unfolding

Each robot has a light flat rod (40 x 3 x 0.6 cm, a wooden slat) in a clip on
its base, and takes it in its gripper when needed (`RobotDriver.hold_tool`).
The rod's handle is bent 40°: the rod lies level when the hand tilts forward
40°. With the hand pointing straight down, an SO-101 reaches only 35 cm at
floor height. The first test run showed what goes wrong otherwise: the IK tilted
the hand 30-45° and the rod met the cloth on its edge.

**The move (`Unpiler.rod_sweep`).** For each missing part:
1. The robot stands on the empty side of the fold, facing the garment, the rod
   held crosswise.
2. It lowers the rod 2 cm past the free edge, the point where the wrist height
   map stops seeing doubled fabric.
3. It backs away at 5 cm/s, so the rod catches the folded layer's edge and
   carries it back over the fold line.

From above the robot can't tell whether a flap lies on top or is tucked
underneath, so it tries two rod heights:
- **"over":** rod bottom one layer up, sliding on the lower layer, for a flap on
  top. Tried first.
- **"under":** rod bottom half a layer up, along the floor, for a tucked flap.

It stops when the check says it's laid out (95%), when the free edge is out of
reach (24 cm behind the fold), or after two sweeps in a row made the garment
worse (there is no undo). In the sim the rod is a kinematic Newton body that the
cloth collides with.

**Test bed (`scripts/make_fold_states.py`, `scripts/fold_fix_eval.py`,
cloud job `fold_fix`).** A garment laid flat with one known fold, the robots
only check and fix it (`spread_run --strategy fix-only`). There are 5 folds:
- shirt sleeve;
- shirt bottom third;
- towel corner;
- towel top 20 cm;
- pants both cuffs 20 cm.

Each fold lies on top or is tucked under, at 2 garment rotations: 20 trials.
Truth is the simulator's flat coverage (`output/cloud/20261202-213257-fold_fix`,
video `output/videos/rod_fix.mp4`):

| fold | on top: start -> final (2 rotations) | tucked under: start -> final |
|---|---|---|
| shirt sleeve | 0.86 -> 0.97, 0.89 | 0.86 -> 0.86, 0.91 |
| shirt bottom third | 0.61 -> 0.77, **1.00** | 0.61 -> **0.97**, 0.84 |
| towel corner | 0.92 -> **1.00**, **1.00** | 0.92 -> 0.71, 0.94 |
| towel top 20 cm | 0.54 -> **1.00**, 0.70 | 0.54 -> 0.55, 0.42 |
| pants cuffs | 0.74 -> 0.79, 0.84 | 0.74 -> 0.63, 0.71 |
| **mean** | 0.73 -> **0.90**: 10/10 better, 5 fully laid out | 0.73 -> 0.76: 4 better, 4 worse |

- **A flap lying on top: the rod works.** Every trial improved and half ended
  fully laid out, often in one or two sweeps.
- **A tucked flap: not solved.** Its free edge is hidden under the garment, so
  the rod can't get under it, except where it lies near the garment's edge
  (shirt bottom). The "over" sweep tried first can push the top layer and make
  it worse.
- Pants cuffs gain little: two narrow legs side by side, and the 40 cm rod
  catches both.
#### Tucked flaps, and telling the two cases apart

**A move for tucked flaps (`Unpiler.tuck_pull`).** A tucked flap's free edge
is hidden under the garment, so the rod can't reach it. Instead:
1. Both robots take the edge on the far side of the garment, away from the
   fold.
2. They draw the garment away by twice the flap's length.

The top layer slides over the flap, which floor friction holds in place, so the
fold rolls back to the flap's end and is gone. The garment ends up flat, just
moved over; for sorting that doesn't matter. It reuses the two-robot edge grab of
spreading.

**Which case is it? (`laundrybot/fold_class.py`)** Before fixing a fold, one
robot holds its wrist camera ~30 cm above it and makes a 4 mm height map. The
finger is kept out of the way: the camera sits behind it. A small classifier
reads the height profile across the place where the doubled fabric ends. Real
fabric shows a sharp hem step for a flap on top and a soft drape over a hidden
one.
- Trained on 358 random simulated folds with the answer known
  (`scripts/train_fold_class.py`, data from `fold_fix_eval.py --random N --dump`).
- Boosted trees: **74% right** (10-fold cross-validated); 86% on the 43% of
  folds where it's confident.
- It is limited by the simulator: the cloth mesh (~3.5 cm between points) can't
  make a hem sharper than a drape, and both sides of the fabric look the same.
  Real cameras should do better, from the hem's sharpness and from seeing the
  garment's inside on a flap folded on top. That needs real images.

**The fix loop (`Unpiler.fix_folds`).** For the biggest missing part:
1. Take the close look and ask the classifier.
2. Try the move for the likelier case, the other as fallback: on top → rod over
   the lower layer, then tuck pull; tucked → tuck pull, then rod along the floor.
3. Moves are remembered per garment part. The tuck pull moves the garment, so
   the fold reappears elsewhere and must not count as new.
4. A move that raised the estimate by 3+ points is repeated; one that can't
   start hands over at once.
5. Two moves in a row that made it worse end it.

**Test bed, the same 20 planted folds** (`output/cloud/20261203-205109-fold_fix`,
which also has a third rotation):

| move choice | flap on top | tucked under | mean |
|---|---|---|---|
| rod only (over, then under) | 0.73 -> 0.90 | 0.73 -> 0.76 | 0.83 |
| tuck pull first, always | 0.73 -> 0.69 | 0.73 -> 0.88 | 0.79 |
| **close look + classifier** | 0.73 -> **0.88** | 0.73 -> **0.90** | **0.89** |

- Per fold, mean over 3 garment rotations (on top / tucked):

  | fold | start | on top | tucked |
  |---|---|---|---|
  | shirt bottom | 0.61 | 0.92 | 0.96 |
  | towel corner | 0.92 | 1.00 | 0.93 |
  | towel top | 0.54 | 0.70 | 0.85 |
  | pants cuffs | 0.74 | 0.82 | 0.85 |
  | shirt sleeve | 0.86 | 0.83 | 0.84 |

  Shirt sleeves end slightly worse than they started.
- Videos: `output/videos/fold_fix_moves.mp4` and
  `output/videos/fold_fix_failure.mp4`.
  - Moves video: shirt bottom on top with the rod, shirt bottom tucked with the
    tuck pull, towel top tucked.
  - Failure video: a shirt sleeve on top, where a tuck pull cost 0.23 before a
    second one won it back, and a towel top needing three tries.
- Still weak:
  - **Sleeves:** a tucked sleeve has no straight edge behind it to pull by,
    and the tuck pull hurts a sleeve lying on top.
  - **Pants cuffs on top:** gain only 0.08 (both legs side by side under one rod).
  - **Towel top on top:** two of three rotations stayed near 0.6 (perhaps
    because the 40 cm rod is narrower than the 50 cm flap; not checked).
- The rod sweep is ~3-10x slower to simulate than the rest (cloth contact with
  a moving body on the GPU), so fix runs need more time.

#### On fresh crumples: more spreads help, fold fixes barely

The same 36 crumpled garments (seeds 300-311, 12 each of shirt, towel, pants),
each spread from the crumple by four strategies (`spread_run`, 900-1200 sim s):

| strategy | start | final | vs learned pick (95% CI) | better / worse | sim s | spreads |
|---|---|---|---|---|---|---|
| learned pick (`edge-learned`) | 0.31 | 0.67 | - | - | 250 | 5.3 |
| + fix folds (`-fix`) | 0.31 | 0.68 | +0.01 (-0.06 .. +0.09) | 19 / 16 | 317 | 7.2 |
| + more spreads (`-more`) | 0.31 | 0.75 | **+0.08 (+0.03 .. +0.13)** | 22 / 11 | 581 | 12.1 |
| + more spreads, then fix folds (`-more-fix`) | 0.31 | 0.77 | **+0.09 (+0.02 .. +0.17)** | 28 / 8 | 619 | 13.4 |

- Against `-more` alone, `-more-fix` is +0.02 (-0.06 .. +0.09): no clear gain.
- Why the fixes add little here:
  - A crumple is rarely one clean fold. After spreading, a garment is often
    only 30-60% laid out, with several overlapping folds.
  - The fix loop is built for one fold.
  - Many fixes can't start: 16 of 50 in `-more-fix`.
  - 21 of 36 garments got no fix at all:
    - 11 were already ~90%+ laid out;
    - 10 (9 of them pants) didn't match their flat shape well enough
      (70-80% inside) to say what was folded. Pants legs splay apart, and
      the shape match is rigid. **Pants are almost never fixed**: a shape
      match that lets each leg turn on its own would help them most.
- Gain per fix that ran in `-more-fix`:
  - rod over the lower layer: +0.065 (10 fixes);
  - tuck pull: +0.005 (14);
  - rod along the floor: -0.003 (10).

  The classifier was trained on clean single folds; on crumples it may be
  sending the robots to the tuck pull too often (a guess, not checked).
- Single runs are very noisy. The same garment can end anywhere from 0.36 to
  1.00 depending on the strategy (towel 300: 0.91 / 0.36 / 1.00 / 0.59).
- The `-more-fix` trials were settled on other machines, so their start
  states differ per garment (by up to 0.3 on the GPU), though not on average
  (0.313 vs 0.309). That adds noise to the pairs but no bias.
- Next ideas, not tried:
  - a shape match with jointed legs and sleeves, so pants get checked;
  - on crumples, fix only with the rod over;
  - spread until the estimate stops rising before fixing;
  - train the classifier on dumps from crumples, not planted folds.
- Runs (`output/cloud/20261203-<id>-spread_eval`): 212158, 212204 and 212210
  (the first three strategies); 231326, 231329 and 231702 (`-more-fix`).
- Videos, four strategies side by side (learned / +fix / +more / +more+fix):
  - `output/videos/crumple_towel_s311.mp4`: 0.38 / 0.58 / 0.56 / 0.95;
  - `crumple_towel_s310.mp4`: 0.41 / 0.94 / 0.86 / 1.00;
  - `crumple_shirt_s306.mp4`: 0.73 / 0.93 / 0.83 / 0.96;
  - `crumple_towel_s305.mp4`: 0.51 / 0.56 / 0.90 / 0.66, where fixes lose;
  - `crumple_shirt_s304.mp4`: 0.53 / 0.93 / 0.91 / 0.36, where `-more-fix`
    loses.

#### Recognition or moves? A run with perfect recognition (the oracle)

`laundrybot/eval/oracle.py` reads the simulator's cloth mesh:
- the folded flaps are the triangles lying upside down;
- the crease is where those meet the rest;
- on top or tucked comes from the flap's height against the fabric at the same spot.

Strategies ending in `-oracle` use it in place of the camera's shape check and
the fold classifier, so the fix loop knows exactly what is folded and which
side. On the 10 planted test folds it gets part, crease direction and side
right every time.

Each of the 36 crumples (seeds 300-311) was run twice on the same machine
from the same start, with and without the oracle (`edge-learned-more-fix` vs
`edge-learned-more-fix-oracle`).

```bash
python scripts/oracle_report.py output/cloud/20261204-{085244,085315,085323,085426,085436,085446,112929,113224,113336,123522}-spread_eval
```

- **Whole run:** 0.739 -> 0.771, +0.032 (-0.04 .. +0.11), 17 garments better
  and 18 worse. Not significant: the spreading stage before the fixes
  dominates the noise.
  - towels +0.109, shirts +0.059, pants -0.071 (12 each).
- **The fix stage alone** (true coverage before and after each fix move):

  | | normal | with oracle |
  |---|---|---|
  | gain per garment | +0.024 | +0.044 |
  | gain per garment that got a fix | +0.039 (22 of 36) | +0.069 (23 of 36) |
  | coverage when fixing starts | 0.68 | 0.62 |

  So perfect recognition nearly doubles what the fixes gain. That is still
  only ~0.07 of the ~0.3-0.4 missing.
- **What's missing when fixing starts** (oracle runs): 0.27 of the flat shape.
  - Half (0.14) is cleanly folded-over flaps. Pants: 0.24 of 0.39;
    shirts: 0.11 of 0.23; towels: 0.06 of 0.20.
  - The other half (0.14) is bunched or crumpled fabric that isn't flipped
    over. No fold move targets it; only spreading does.
  - After the oracle fix stage, 0.12 is still folded. **With perfect
    knowledge the moves cleared only ~1/7 of the folded area.** Towels went
    0.06 -> 0.03, shirts 0.11 -> 0.09, pants 0.24 -> 0.23 (almost nothing).
- **Why the oracle fix stages stopped:**
  - 15: every move was tried on the known folds and they stayed (e.g. a
    shirt with 1821 cm^2 of its body folded, pants with a 1220 cm^2 leg fold);
  - 4: hit the 6-move limit with folds left;
  - 4: two moves in a row made it worse;
  - 13: nothing (or only < 100 cm^2) left folded.
- **Each move with the true side known** (mean true gain):
  - flap tucked, tuck pull: **+0.077** (11). The best move, though 15 more
    tuck pulls couldn't start: no straight far edge to take.
  - flap on top, rod over: +0.033 (30). By flap size: +0.050 under
    300 cm^2, +0.048 for 300-800 cm^2, -0.003 for 800 cm^2 and over. The rod
    sweep works on small and medium flaps and fails on big ones.
  - the fallbacks hurt: tuck pull on a flap on top -0.015 (10); rod along
    the floor on a tucked flap -0.019 (13).
- **A bug the oracle runs found:** the rod's reach check kept its 5 mm margin
  only on the outside. A rod position just inside the arm's inner limit
  passed, then failed mid-move and ended the trial (three oracle trials).
  Fixed: both margins are checked, and a sweep the arm can't make puts the
  rod back and counts as not started.
- Three of the first machines ran 2-5x slower than the rest, and two hit
  their time limit; their garments were rerun. Cause unknown (not the driver
  version: another machine on the same one ran normally).

**Answer: on crumples the moves are the bigger limit, not recognition.**
Better recognition is worth about +0.02 per garment in the fix stage. The larger losses:
- the rod sweep can't lay back big flaps (the rod is 40 cm wide, reaches
  44 cm, and the flaps here are often 30+ cm deep; why it fails isn't checked);
- pants folds barely move with any of the moves;
- half of what's missing isn't a fold at all.

Next, in order:
1. a better move for big flaps on top, e.g. lift and carry the flap's free
   edge with two robots, as the tuck pull does from the other side;
2. no fallback move that is known to hurt (knowing the side, skip it);
3. more spreading for the bunched half.

#### The move lab: finding moves that work, recognition aside

The oracle run said the moves are the bigger limit. So: find moves that
physically lay out every kind of fold, given perfect recognition, before
worrying about recognising anything. `scripts/move_lab.py` tries every move
from the very same saved state, told everything by the simulator's oracle
(what is folded, which side, where every point of the garment belongs), and
records the true gain. A trial runs one move, repeated while it helps, up to
3 moves.

States (45 with a fold): planted folds - the 10 standard ones and 24 random
ones (any direction, 8-24 cm deep, on top or tucked) - and real crumples,
spread normally first (edge-learned-more) and taken as the spreading left
them (crumple seeds 300-307; 9 of the 24 crumples spread to 98-100% on their
own, nothing to fix).

New moves (`laundrybot/unpile.py`, oracle-driven for now):
- **peel**: unfold a flap the way it was folded, backwards - pinch its
  far points (top layer only) and lay them back where they belong across the
  crease, with the fold primitive (`plan_fold` + `carry`); two robots, or one
  if there's no room for two. **peel1**: one robot, the single farthest point.
- **place**: the same, for the most misplaced fabric on top anywhere (fit to
  the whole garment), fold or not.
- **tuck-any**: the tuck pull from any two body points instead of a
  straight edge.

```bash
python scripts/cloud/runpod_launch.py run move_lab --gpus batch --args "--random 12 --first 0 --workers auto --fix-max 3" --max-minutes 180
python scripts/cloud/runpod_launch.py run move_lab --gpus batch --args "--crumples 300 301 --workers auto --fix-max 3" --max-minutes 210
python scripts/move_lab_report.py output/cloud/<the lab runs>      # output/move_lab/round2_report.md
python scripts/plot_fold_state.py --item shirt --seed 0 out.png <state.npz> ...   # layers, grabs and places drawn
```

Results (7 machines, ~$4 in all including the false starts below):

| | planted folds (30) | crumples (15) |
|---|---|---|
| rod over (existing) | +0.078, worse in 8 | -0.004, worse in 5 of 11 |
| tuck pull (existing) | +0.044 | -0.015 |
| **peel** | **+0.189, never worse** (24) | **+0.177** (9) |
| peel1 | +0.168, never worse | +0.099 |
| **place** | +0.181, never worse | **+0.172** (12) |
| tuck-any | -0.019 | +0.030 |
| best move per state | +0.223; 86% of the folded area unfolded, coverage 0.96 | +0.187; 66% unfolded, coverage 0.78 |

- **Flaps on top are solved**, any size: carrying the flap's far points back
  where they belong takes a 1000 cm^2 towel flap from 0.57 to 1.00 in one
  move, a shirt sleeve from 0.84 to 0.97, a crumpled shirt's big flap +0.51.
  The rod does well only on clean planted towel folds (+0.20 to +0.35);
  elsewhere +0.01 to +0.09, and about zero on crumples.
- **Tucked flaps are not**: the best is still the existing tuck pull / rod
  under on planted folds (+0.19 / +0.45 on towels), and on crumples nothing
  works reliably. 3 of the 4 states no move helped are tucked flaps on
  crumples (pants seat, shirt bottom, towel corner): pulling the body drags
  the tucked flap with it and shears the garment.
- What's missing on crumples after the best move is mostly bunched fabric,
  not folds.

Bugs the lab found on the way (each made a move look bad that wasn't):
- the "top layer" pinch took 12 mm, but a fold's two layers lie 8 mm apart
  in the sim: it held both and dragged the whole garment. The lab moves pinch
  4 mm (`pick(depth=...)`).
- planted folds aren't always stable: a strip along a sleeve flipped the
  whole sleeve over by itself in the first second (-0.2 charged to every
  move). The lab lets the cloth settle 10 s before measuring the start.
- a garment lying face down is the mirror image of its flat layout; the
  oracle's fit only rotated, so every goal was 0.3-0.5 m off. It now fits the
  mirrored layout.
- after settling, part of a flap next to its crease lies flat and stops
  counting as flipped; the flap is now everything out of place joined to the
  flipped part.
- a curled-up sleeve end: the fingertip came down beside it and pinched the
  body below (-0.58). Grabs are now the middle of a flat top-layer triangle.

One trial per state and move is noisy: the same peel from the same saved
state, with the same grab and place, gave +0.126 on a cloud GPU and -0.003 on
a CPU (shirt sleeve), and +0.16 to +0.46 for the towel across runs. The
averages over 24+ states hold; how often each move works on a given
situation needs repeats. Videos: `output/videos/move_lab_peel_towel.mp4`
(0.57 -> 0.80) and `move_lab_peel_sleeve.mp4` (a repeat where carrying the
sleeve dragged the shirt along instead).

Next: repeats to measure each move's success rate; a move for tucked flaps on
crumpled garments (the one situation left without one); then recognition: telling which points are where well enough
to drive peel / place from the cameras.

### Staying in view

The floor markers also mark out the robots' work area: robots never plan to
leave it, and back-offs are shortened near its edge.

If the ceiling camera loses a robot anyway (lifted cloth hides its marker, it
drove out of view), the robot finds itself with its **front camera**:

- Flat floor markers are no use here: from 10 cm up they're seen almost
  edge-on beyond ~0.6 m. Instead a few printed A4 markers are taped low on the
  walls (skirting-board height). **Nobody measures where**: while the ceiling
  camera tracks a robot, the director maps every wall marker its front camera
  sees, then fits each marker to all its sightings at once (`LandmarkMap`).
- Lost from above, the robot's pose comes from the mapped markers (solving
  only x, y, heading, since the camera's mount is known), smoothed by a small
  Kalman filter driven by the speed commands (`PoseFilter`). It ignores a
  fix that doesn't fit; a run of fixes that agree elsewhere means the robot
  was moved, and it starts over.
- If no marker is in view and it isn't holding cloth, it turns on the spot to
  look for one; otherwise it creeps back toward the middle. After 20 s the
  task aborts instead of hanging.

```bash
python scripts/relocalize_demo.py     # map, then drive r0 hidden from the ceiling camera, then "kidnap" it
```

Result (sim): all 10 wall markers mapped to ~1.5 cm. With r0 hidden from the
ceiling camera it reached all three goals on its front camera alone: pose
error 3 cm on average (7 cm worst), heading 0.5 degrees. Moved
elsewhere unseen, it noticed and found itself again in 2 s (4.6 cm off).
Good enough to keep driving and get back into view, but folding still needs
the ceiling camera's ~1 cm.

## Honest limitations (what's simplified)

| Simplification | Reality | Plan |
|---|---|---|
| "Magic pinch" gripper: closing grabs the fabric (all stacked layers) under the fingertip | Pinching thin fabric off a surface is the hardest physical bit | Prototype gripper on real hardware early; learn grasping from teleoperated demos |
| Shirt and pants are single flat layers | Real garments are front + back sewn together (flattened tubes) | Two-layer meshes with seams; matters most for unfolding |
| Arm lifts to 30 cm | Folding 1 m pants in half ideally lifts the hems 50 cm; the fabric drags over itself | Taller arm, or fold in thirds / drag-fold on purpose |
| Shirt keypoints from geometry rules | Wrinkles, collars, buttons break hand-written rules | Learned keypoint detector, trained on rendered shirts |
| Solid blue towel, plain floor; colour threshold finds it | Patterned clothes, on a bed, in a pile | Swap `ClothDetector` for a learned segmenter (train on synthetic renders from this sim + real photos) |
| Towel starts laid flat | Laundry arrives crumpled | Flattening / unfolding is its own (harder) task, next big milestone |
| Robots avoid each other with simple keep-out squares, and take turns when routes cross | Furniture, pets, more robots | Proper multi-robot planner |
| Arm reaches forward only (planar, 3 pitch joints) | SO-101 also has pan + wrist roll | Add when needed; the base turning covers it for now |
| Wrist cameras give exact depth (sim renders it) | SO-101 wrist cameras are plain RGB; cheap stereo or depth-from-motion is noisy | Learn depth from the two robots' views (or a tiny stereo pair); the edge models must be retrained on noisy heights |
| Cloth simulated as stretch-free mesh, no bending stiffness | Real fabrics vary a lot | Fine for planning; real behaviour comes from real data |
