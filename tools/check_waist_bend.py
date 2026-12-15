#!/usr/bin/env python3
"""Solve a spine-bend stress clip on robots and print how each one takes the bend: the check of a robot with fewer
than three waist joints.

    check_waist_bend.py [ROBOT ...]        (default: assets/t800pro a3_ultra_t3d0 unitree_g1)

The clip is synthetic and needs no dataset: the standing human of frame 0 of the test clip (tests/data/soma_ref.npz,
on the test rig tests/data/soma_rig.npz) with its feet planted bends its spine 25 deg to each side (0 to 2 s), 40 deg
forward (2 to 4 s) and twists 40 deg each way (4 to 6 s). Each bend is a world rotation shared in thirds by Spine1,
Spine2 and Chest. Per robot the tool prints the hard-constraint violations, the mean slot error per phase (cm at
human scale), the pelvis tilt, the waist joint ranges used, the joints at a limit and QA measures. It exits 1 when a
solve has a hard-constraint violation. Run it from the checkout.
"""
import dataclasses
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

import roto
from roto.datasets import soma, timing
from roto.kin import hinges
from roto.retarget import qa
from roto.retarget.clip import Clip, build_problem

RIG = "tests/data/soma_rig.npz"
REF = "tests/data/soma_ref.npz"
FPS, FRAMES = 120, 720
SPINE = ("Spine1", "Spine2", "Chest")
SIDE, FORWARD, TWIST = np.radians(25), np.radians(40), np.radians(40)
PHASES = (("side", 0, 2), ("forward", 2, 4), ("twist", 4, 6))
HARD = ("ground", "limit", "tendon", "velocity", "collision")
CHUNK = 64


def bends(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(side, forward, twist) spine angles (rad) at the times t (s)."""
    side = np.where(t < 2, SIDE * np.sin(np.pi * t), 0.0)
    forward = np.where((t >= 2) & (t < 4), FORWARD * 0.5 * (1 - np.cos(np.pi * (t - 2))), 0.0)
    twist = np.where(t >= 4, TWIST * np.sin(np.pi * (t - 4)), 0.0)
    return side, forward, twist


def bend_source(bvh: Path, rig: dict) -> tuple[roto.Source, np.ndarray]:
    """(the source of the bend clip on the bound rig ``rig``, the source time of every output frame (s))."""
    names, _, _, channels, values, _ = soma.read_bvh(bvh)
    public, parent = rig["public_joint_names"].tolist(), rig["public_parent_ids"]
    rot, hips = soma.local_pose(names, channels, np.tile(values[:1], (FRAMES, 1)), rig)
    side, forward, twist = bends(np.arange(FRAMES) / FPS)
    zero = np.zeros(FRAMES)
    # SOMA frame: x left, y up, z forward; a third of every bend at each spine joint
    turn = (Rotation.from_rotvec(np.c_[zero, twist, zero] / 3) * Rotation.from_rotvec(np.c_[forward, zero, zero] / 3)
            * Rotation.from_rotvec(np.c_[zero, zero, side] / 3)).as_matrix()
    for name in SPINE:
        k = public.index(name)
        above = soma.forward_kinematics(rot, hips, rig)[:, parent[k], :3, :3]
        rot[:, k] = np.einsum("fji,fjk,fkl,flm->fim", above, turn, above, rot[:, k])
    tau = timing.source_frames(FRAMES, FPS, float(rig["smpl_scale"]))
    feet = [public.index(n) for n in ("LeftToeBase", "RightToeBase", "LeftFoot", "RightFoot")]
    points, normals, tracks = [], [], []
    for c in range(0, len(tau), CHUNK):
        t = tau[c:c + CHUNK]
        lo, hi = int(t[0]), int(np.ceil(t[-1]))
        G = soma.forward_kinematics(*timing.resample(rot[lo:hi + 1], hips[lo:hi + 1], t - lo), rig)
        v = soma.to_retarget_frame(soma.skin(soma.skinning_rig(G, rig), rig), rig)
        points.append(soma.slot_points(v, rig))
        normals.append(soma.slot_normals(v, rig))
        tracks.append(soma.to_retarget_frame(G[:, feet][..., :3, 3], rig))
    tracks = np.concatenate(tracks)
    src = roto.Source(fps=timing.OUTPUT_FPS, targets=np.concatenate(points), normal_targets=np.concatenate(normals),
                      toe=tracks[:, :2], heel=tracks[:, 2:])
    return src, tau / FPS


def check(name: str, bvh: Path) -> bool:
    """Solve the bend clip on the robot ``name`` and print its measures -> whether no hard constraint is violated."""
    robot = roto.load_robot(name)
    rig = soma.bound_rig(robot, RIG)
    scale, slots = float(rig["smpl_scale"]), robot.slots
    src, sec = bend_source(bvh, rig)
    floor = soma.estimate_floor(src.targets / scale, slots["body_names"], slots["foot_body_names"])
    down = np.array([0.0, 0.0, scale * floor["z0"]])
    src = dataclasses.replace(src, targets=src.targets - down, toe=src.toe - down, heel=src.heel - down)
    q, info = roto.solve(build_problem(Clip(source=src, name="bend", info={}), robot))

    model = mujoco.MjModel.from_xml_path(str(robot.model_path))
    data = mujoco.MjData(model)
    body = np.array([model.body(str(n)).id for n in slots["body_names"]])
    tracked = slots["point_costs"] > 0
    err, tilt = np.zeros(len(q)), np.zeros(len(q))
    for t in range(len(q)):
        data.qpos[:] = q[t]
        mujoco.mj_kinematics(model, data)
        p = data.xpos[body] + np.einsum("nij,nj->ni", data.xmat[body].reshape(-1, 3, 3), slots["local_pos"])
        err[t] = np.linalg.norm(p - src.targets[t], axis=1)[tracked].mean() / scale * 100
        tilt[t] = np.degrees(np.arccos(np.clip(data.xmat[1].reshape(3, 3)[2, 2], -1.0, 1.0)))
    met = qa.trajectory_metrics(model, q, src.fps, src.toe, src.heel, slots, src.targets)
    waist, at_limit = {}, {}
    for j, a in zip(*hinges(model)[::2]):
        joint, (lo, hi) = model.joint(j).name, model.jnt_range[j]
        frac = float(((q[:, a] - lo < 1e-4) | (hi - q[:, a] < 1e-4)).mean())
        if frac > 0.02:
            at_limit[joint] = round(frac, 2)
        if "waist" in joint.lower() or "torso" in joint.lower():
            waist[joint] = [round(float(np.degrees(q[:, a].min()))), round(float(np.degrees(q[:, a].max())))]
    viol = info["max_violations"]
    print(f"\n== {name}: {len(q)} frames, scale {scale:.3f}, {info['iterations']} iterations, {info['reason']}")
    print("   hard-constraint violations: " + ", ".join(f"{k} {viol[k]:.2e}" for k in HARD))
    print(f"   slot error, cm at human scale: standing {err[0]:.2f}; " + "; ".join(
        f"{p} mean {err[(sec >= a) & (sec < b)].mean():.2f} max {err[(sec >= a) & (sec < b)].max():.2f}"
        for p, a, b in PHASES))
    print("   pelvis tilt, deg: " + "; ".join(
        f"{p} max {tilt[(sec >= a) & (sec < b)].max():.1f}" for p, a, b in PHASES))
    print(f"   waist joints used, deg [min, max]: {waist}")
    print(f"   joints at a limit (fraction of frames): {at_limit}")
    print(f"   QA: sole slip {met['slip_cms']:.2f} cm/s, ground slip p95 {met['ground_slip_cms_p95']:.2f} cm/s, "
          f"penetration {met['pen_max_mm']:.2f} mm, self-collision {met['selfcol_max_mm']:.2f} mm")
    return all(viol[k] <= 1e-6 for k in HARD)


def main() -> None:
    robots = sys.argv[1:] or ["assets/t800pro", "a3_ultra_t3d0", "unitree_g1"]
    with tempfile.TemporaryDirectory() as tmp:
        bvh = Path(tmp) / "stand.bvh"
        bvh.write_text(str(np.load(REF)["bvh"]))
        ok = [check(name, bvh) for name in robots]
    sys.exit(0 if all(ok) else 1)


if __name__ == "__main__":
    main()
