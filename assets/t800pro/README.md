# EngineAI T800 Pro

The EngineAI (众擎) T800 Pro with its fingers frozen in a closed fist. Its waist has one joint, the yaw
`J12_TORSO_YAW`; there is no waist roll or pitch.

![the test clip of roto on the T800 Pro](preview.png)

| file | content |
|---|---|
| `t800pro_retarget.xml` | the MJCF the solver loads, with a free root joint |
| `meshes/` | the 44 OBJ meshes of the MJCF, unmodified upstream files |
| `retarget_slots.npz` | the robot side: 426 slots, the bind pose, 5122 floor samples, the foot and centre bodies |
| `soma_targets.npz` | the SOMA binding, **bound to the public test rig** (see [Binding](#binding)) |
| `parc_targets.npz` | the PARC binding: 256 slots on 26 bodies |
| `fist_fingers.json` | the finger joint angles (rad) of the closed fist |
| `urdf/serial_t800pro.urdf` | the upstream URDF with the velocity limits of `limit_overrides.json`: the source of the joint ranges and velocity limits |
| `limit_overrides.json` | velocity limits (rad/s) that replace upstream values: the four wrist joints at 7 |
| `licenses/BSD-3-Clause-EngineAI.txt` | the license of the robot description |

The MJCF and meshes derive from
[engineai-robotics/engineai_robotics_native_sdk](https://github.com/engineai-robotics/engineai_robotics_native_sdk)
(`assets/resource/robot/t800pro/`, commit `6065bb219e3c15cbf93ab240fcfd737d6f007816`) under the BSD 3-Clause
License; keep that notice when redistributing.

## Use

`t800pro` is not a name of `roto.ROBOTS`; pass the directory:

```
uv run roto one CLIP.bvh OUT.npz --robot assets/t800pro
uv run roto parc CLIP.pkl OUT.npz --robot assets/t800pro
```

## Model

- Root body `LINK_BASE` with a free joint, and 29 hinges: legs 6 + 6, waist 1 (yaw), arms 7 + 7, head 2. `qpos` has
  36 entries. Mass 85.23 kg.
- Each hinge has the `<limit lower upper>` of the URDF as its `range`, and the `<limit velocity>` (rad/s) as the
  `<custom>` numeric `velocity_limit/<joint>` (`tools/write_urdf_limits.py`). roto enforces both as hard limits.
- The four wrist joints (`J18`, `J19`, `J32`, `J33`) have 7 rad/s, the value the robot's operator gives; the
  upstream URDF has 1 rad/s there, against 23 to 35 rad/s for every other joint. `limit_overrides.json` holds the
  four values and `tools/build_t800pro_model.py` writes them into the shipped URDF, which otherwise equals the
  upstream file.
- Narrow ranges that clips reach: ankle pitch ±0.68 rad, ankle roll −0.35 to 0.17 rad, wrist pitch ±0.44 rad.
- No finger joints (14 in the upstream model): each finger link is a rigid child of its parent, turned about its
  joint axis by its angle of `fist_fingers.json` (`tools/build_t800pro_model.py`). The fist is hand-set, not a pose
  from EngineAI; every angle lies in its joint range.
- Each hand is one convex hull of its finger meshes on `LINK_WRIST_ROLL_<side>` (`tools/build_hand_hull.py`): extent
  101.6 x 91.3 x 101.6 mm.
- 30 collision geoms, one convex hull per body (`tools/build_colliders.py`). Those of the two wrist pitch links and
  the head pitch link collide with no geom. 301 self-collision pairs.
- The MJCF holds none of the light, sites, actuators, sensors, textures and materials of the upstream model.
- The bind pose has all hinges at zero except shoulder roll ±π/2 (a T-pose), root at (0, 0, 1.03).

## One waist joint

roto has no torso orientation target: the torso follows the slot points and normals on `LINK_BASE` (57 slots) and
`LINK_WAIST_YAW` (131 slots), which are rigid with each other except in yaw. A spine bend of the human forward or to
the side therefore goes into the root (the whole trunk tilts) and the hips.

The point costs of the segments are a weak lever here. On the two test clips, a `torso` cost of 2 in place of 20,
all upper-body costs at a quarter, or foot costs times 3 and leg costs times 2 each change the leg slot error by
under 0.1 cm and the pelvis tilt in a bend by under 1.5°. The scale of the source is the strong lever
([Height fit](#height-fit)).

## Height fit

`tools/bind_robot.py` scales every source by the robot's height extent over the human's. The T800 Pro has long
legs for its height: at that scale (1.736 m) its hip, torso and leg slots sit about 4 % of the height above their
human targets, it stands with its knees bent 0.85 rad, and its feet do not leave the ground on the test clip.
`tools/fit_robot_height.py` replaces `robot_height` by a least-squares height of the slots at rest; the extent
stays in `robot_height_extent`.

The shipped height is the fit to the legs and feet, `--parts lower`: 1.868 m, ratio 1.076. It favours the lower
body: the feet lift and plant as the source does, and the head, torso and hip targets lie above their slots. The
fit to every segment, `--parts all`, gives 1.807 m, ratio 1.041 (against the same rig the fits to every segment
are 1.002 on the A3 and 0.984 on the G1).

On the test clip of roto (`tests/data/soma_ref.npz`, a 25 cm step with each foot, lifted 6 cm, then a crouch):

| | extent 1.736 m | all segments 1.807 m | legs and feet 1.868 m (shipped) |
|---|---|---|---|
| status, QA flags | ok, none | ok, none | ok, none |
| hard-constraint violations | none | none | none |
| knee bend standing, rad | 0.85 | 0.62 | 0.40 |
| ankle rise in a step | 2 of 58 mm | 18 of 62 mm | 39 of 64 mm |
| `ground_slip_cms_p95` | 159 | 21 | 1.8 |
| `contact_disagree_cms_p95` | 2.0 | 1.6 | 1.2 |
| leg and foot slot error, cm | | 4.72 | 4.34 |
| torso slot error, cm | | 3.88 | 4.44 |
| head slot error, cm | | 4.47 | 6.84 |

The shipped robots lift 32 of 58 mm (A3) and 36 of 46 mm (G1) on the same clip. A ratio above 1.085 lifts the feet
no further and raises the leg error again (4.60 cm at 1.10). The ankle pitch is at its limit of −0.68 rad in the
crouch (17 % and 14 % of the frames, left and right). The scale also sets the size and timing of the motion: steps
scale by the ratio and durations by its square root.

The fit depends on the human of the rig. Bound to the BONES-SEED rig (seed 0), the fit to the legs and feet is
1.916 m, ratio 1.104; the numbers above are on the test rig. To choose the ratio on real clips, set it by hand and
compare runs:

```
for r in 1.06 1.08 1.10 1.12; do
  uv run python tools/fit_robot_height.py assets/t800pro ~/.cache/roto/soma_rig.npz --ratio $r
  uv run roto run --stems stems.txt --bvh-root $B --out out_r$r --workers 16 --robot assets/t800pro --limit 50
  uv run python tools/summarize_run.py out_r$r --bvh-root $B > out_r$r/summary.txt
done
```

## Spine-bend check

`tools/check_waist_bend.py` solves a synthetic clip that needs no dataset: a standing human with planted feet bends
its spine 25° to each side, 40° forward and twists 40° each way. On this robot and, for reference, the two robots
with three waist joints:

| | T800 Pro | A3 | G1 |
|---|---|---|---|
| hard-constraint violations | none | none | none |
| slot error standing, cm at human scale | 4.21 | 3.87 | 4.03 |
| slot error in the side bend, mean | 4.55 | 3.97 | 4.03 |
| slot error in the forward bend, mean | 4.38 | 4.05 | 4.02 |
| slot error in the twist, mean | 4.25 | 4.05 | 4.06 |
| pelvis tilt in the side bend, max | 13.1° | 1.9° | 2.5° |
| pelvis tilt in the forward bend, max | 23.0° | 4.1° | 5.9° |
| waist yaw used | −32° to 34° | −32° to 31° | −36° to 36° |
| sole slip, cm/s | 0.22 | 0.07 | 0.00 |

The T800 Pro takes the twist in its waist joint and the two bends in the pelvis: the whole trunk tilts over the
hips, the feet stay planted, and no joint reaches a limit. The slot error grows by up to 0.3 cm in the bends, where it stays flat on the robots with a waist roll and pitch.

## Tests

`uv run pytest` runs the test suite of roto on every asset directory, this one included: the assets agree, every
hinge has its URDF range and velocity limit, one hull collider per body, and `roto one` on the test clip.

Not tested: BONES-SEED clips and PARC clips (no data in the repository), so real motions with large steps, floor
contact of the hands or knees, or fast wrist motion have not run on this robot. The PARC
binding keeps the height-extent scale; the height fit applies to the SOMA binding only.

## Binding

The shipped `soma_targets.npz` and the slots of `retarget_slots.npz` are the binding to `tests/data/soma_rig.npz`,
the SOMA rig at the MHR mean identity, with seed 0: the repository has no BONES-SEED data. For BONES-SEED clips,
bind to your own rig (`roto prepare`) and fit the height again:

```
T=assets/t800pro
uv run --no-project --python 3.12 --with-requirements tools/bind_requirements.txt \
    python tools/bind_robot.py $T <SOMA rig>
uv run python tools/fit_robot_height.py $T <SOMA rig> --parts lower
```

## BONES-SEED workflow

From the checkout, with the BONES-SEED download in `~/bones_seed` (`soma_shapes/` and the extracted
`soma_uniform/bvh/`). In a shell that has sourced ROS, run `unset PYTHONPATH` first: the ROS Python packages on
it break `pytest` and can shadow packages of the environments.

1. The rig and the binding, once (the binding trains for 500 epochs on the CPU):

```
uv sync --group prepare
uv run roto prepare --bones-seed ~/bones_seed
uv run --no-project --python 3.12 --with-requirements tools/bind_requirements.txt \
    python tools/bind_robot.py assets/t800pro ~/.cache/roto/soma_rig.npz
uv run python tools/fit_robot_height.py assets/t800pro ~/.cache/roto/soma_rig.npz --parts lower
uv run pytest -n 4 tests/test_robots.py
```

`pytest` then tests the new binding on the test rig, which shares the mesh topology; `check_waist_bend.py` runs on
it too.

2. The stem lists. `tools/select_stems.py` sorts every clip of the tree with the rules of `bones_seed/exclude.txt`
and `bones_seed/floor.txt`. Most rules are regular expressions on the clip name; the lines `props: ...` and
`position: ...` read the `content_props` and `content_body_position` columns of the metadata of the dataset, which
tell apart clips of one name (5 of the 505 `dancing_routine_V001` clips start on a 50 cm box):

```
B=~/bones_seed/soma_uniform/bvh
M=~/bones_seed/metadata/seed_metadata_v004.csv
(cd $B && for f in */*.bvh; do k=${f#*/}; echo "${f%%/*}__${k%.bvh}"; done) > all_stems.txt
uv run python tools/select_stems.py all_stems.txt --metadata $M
```

- `stems_excluded.txt`: the human stands on, sits on or leans on something roto does not model (boxes, stairs,
  ladders, chairs, tables, walls, crutches), 5 % of the clips. roto reads a BVH clip as flat ground, so the robot
  would float or sit in the air.
- `stems_floor.txt`: flat ground, but more than the feet carry the body or the body turns over (sitting and
  kneeling on the floor, crawling, lying, handstands, rolls, flips), 8 % of the clips. roto retargets them; they
  are a set of their own for a robot with one waist joint and closed fists.
- `stems_main.txt`: every other clip, 87 %. Each list holds the original clips before their mirrored copies.

The metadata also describes each clip in words, and `tools/audit_stems.py` lists the motions of a stem list whose
description or columns name a support, a prop or the floor; `--show NAME ...` prints every description of a motion:

```
uv run python tools/audit_stems.py stems_main.txt $M --out audit_main.txt
uv run python tools/audit_stems.py stems_main.txt $M --show praying body_search
```

The list is for reading, not a filter: a mimed prop matches like a real one ("looks over a fence"), a word like
"on the ground" matches standing clips, and the columns are not reliable alone (`scissor_kick_R`, an exercise lying
on the back, carries the body position "standing"). The rules hold what a reading of the list for the main clips
found: about 300 more excluded clips (hiding behind a wall with a hand on it, eating and playing cards on a chair,
obstacle courses) and 870 more floor clips (`mohak_*` on all fours, kneeling gestures such as `body_search`, lying). Clips with a tool
or an object in the hands, at shelves, doors, tables or a wall they strike stay in the main list, as do the mimed
`horse_riding_R` and `on_the_edge`, `legs_relax` and `jump_and_land_*`. A clip whose columns and descriptions say
nothing of its support is beyond this check.

3. The batch and its summary:

```
uv run roto run --stems stems_main.txt --bvh-root $B --out out_t800pro --workers 120 --robot assets/t800pro
uv run python tools/summarize_run.py out_t800pro --bvh-root $B --csv out_t800pro/summary.csv --workers 120
```

A clip that uses the 30 iterations of the SQP carries the QA flag `stop`: jumps do so most often. Its trajectory
holds every hard constraint, and more iterations finish it:

```
uv run python tools/resolve_stopped.py out_t800pro --bvh-root $B --workers 120
```

`tools/group_run.py out_t800pro` groups the table of `--csv` by motion name. `tools/train_stems.py stems_main.txt
out_t800pro > stems_train.txt` keeps the stems of the list that the run solved without the flag `stop`. `summarize_run.py` prints the status and QA flag counts, the joints at their velocity and position limits, the foot
lift ratio against the source and the worst clips. `roto run` resumes: a second call solves only the clips without
an output. Give it flat-ground clips only.

4. A look at the result. `tools/render_clip.py` renders clips as videos, the robot beside the source points it
tracked, with a sheet of 12 frames per clip:

```
MUJOCO_GL=egl uv run --with pyopengl --with imageio-ffmpeg python tools/render_clip.py out_t800pro \
    --stems stems_look.txt --bvh-root $B
```

## Rebuild

`<SDK checkout>` is a checkout of engineai_robotics_native_sdk at the commit above, `<PARC checkout>` one of
[PARC](https://github.com/mshoe/PARC) at commit `846ed98`.

```
T=assets/t800pro
uv run python tools/build_t800pro_model.py <SDK checkout>/assets/resource/robot/t800pro $T
uv run python tools/write_urdf_limits.py $T/t800pro_retarget.xml $T/urdf/serial_t800pro.urdf
uv run python tools/build_retarget_slots.py $T --model t800pro_retarget.xml \
  --foot-bodies LINK_ANKLE_ROLL_L LINK_ANKLE_ROLL_R --center-body LINK_WAIST_YAW --bind-root 0 0 1.03 \
  --bind-qpos J14_SHOULDER_ROLL_L=1.57079632679 J28_SHOULDER_ROLL_R=-1.57079632679
uv run python tools/build_hand_hull.py $T LINK_WRIST_ROLL_L LINK_WRIST_ROLL_R
uv run python tools/build_colliders.py $T/t800pro_retarget.xml
uv run --no-project --python 3.12 --with-requirements tools/bind_requirements.txt \
    python tools/bind_robot.py $T <PARC checkout>/data/assets/humanoid.xml
uv run --no-project --python 3.12 --with-requirements tools/bind_requirements.txt \
    python tools/bind_robot.py $T <SOMA rig>
uv run python tools/fit_robot_height.py $T <SOMA rig> --parts lower
```

`build_colliders.py` takes about an hour on two cores: the meshes are dense, and the head pitch link is tested
against the torso and head hulls over its whole joint grid. The shipped files are builds under MuJoCo 4.0.1, the
bindings under MuJoCo 3.3.7 with torch 2.4.1.
