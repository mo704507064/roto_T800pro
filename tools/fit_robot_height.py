#!/usr/bin/env python3
"""Set the ``robot_height`` of a SOMA binding to the height of the human whose slots best match the robot's.

    fit_robot_height.py ASSET_DIR RIG.npz [--parts all|lower|PART,...] [--ratio R] [--dry-run]

tools/bind_robot.py writes ``robot_height`` of ASSET_DIR/soma_targets.npz as the height extent of the robot at its
bind pose, and the SOMA reader scales every source by ``smpl_scale`` = robot_height / human height. That scale puts
the top of the human head at the top of the robot. A robot whose legs are long for its height (its head and neck
short) then gets every leg, hip and torso target below the slot it belongs to: it stands with bent knees and its feet
stay pressed to the ground. The T800 Pro is such a robot.

This tool fits the scale to the slots instead. With both figures standing on the floor in their rest poses (the SOMA
T-pose template of RIG.npz, the robot bind pose), r_k is the height of robot slot k above the floor (m) and h_k the
height of its SOMA slot over the template height. The fitted height is the weighted least-squares H of r_k = H h_k
over the slots with a point cost of the chosen segments:

    H = sum_k w_k r_k h_k / sum_k w_k h_k^2,    w_k = point_costs[k].

``--parts`` chooses the segments (``part_names`` of retarget_slots.npz): ``all`` (default) every segment, ``lower``
the legs and feet (the UpLeg, Leg and Foot segments), or a comma-separated list of segment names. ``lower`` matches
the human to the robot's legs: the feet lift and plant as the source does, and the head, torso and hip targets of
a long-legged robot then lie above their slots.

``--ratio R`` skips the fit and sets the height to R times the extent, for a scan of the scale on real clips.

It replaces ``robot_height`` (the extent stays in ``robot_height_extent``). The robot floor is the lowest floor
sample of retarget_slots.npz at the bind pose. Run it after every SOMA call of tools/bind_robot.py, which writes the
extent again.
"""
import argparse
from pathlib import Path

import mujoco
import numpy as np

DOC_HEIGHT = ("() float32, m. The height of the human whose slots best match the robot's: the weighted least-squares "
              "H of r_k = H h_k over the slots with a point cost of the segments {parts}, r_k the height of robot "
              "slot k above the floor at the bind pose and h_k the height of its SOMA slot over the height of the "
              "SOMA T-pose template (tools/fit_robot_height.py); smpl_scale is this over the y-extent of the SOMA "
              "T-pose template")
DOC_RATIO = ("() float32, m. {ratio} times robot_height_extent, set by hand (tools/fit_robot_height.py --ratio); "
             "smpl_scale is this over the y-extent of the SOMA T-pose template")
LOWER = ("UpLeg", "Leg", "Foot")   # the name endings of the leg and foot segments
DOC_EXTENT = ("() float32, m. The y-extent of the robot point cloud of tools/bind_robot.py at the bind pose, the "
              "robot_height that tool wrote")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("asset_dir", type=Path)
    ap.add_argument("rig", type=Path)
    ap.add_argument("--parts", default="all", help="all, lower (legs and feet) or segment names, comma-separated")
    ap.add_argument("--ratio", type=float, help="set the height to this ratio of the extent in place of the fit")
    ap.add_argument("--dry-run", action="store_true", help="print the fit and keep the file")
    args = ap.parse_args()
    slots = dict(np.load(args.asset_dir / "retarget_slots.npz"))
    soma = dict(np.load(args.asset_dir / "soma_targets.npz"))
    rig = np.load(args.rig)

    tv = rig["template_vertices"].astype(np.float64)
    tri = tv[rig["faces"][soma["slot_face_ids"]]]                       # (K, 3 corners, 3)
    human = np.einsum("kcx,kc->kx", tri, soma["slot_bary"].astype(np.float64))
    h = (human[:, 1] - tv[:, 1].min()) / np.ptp(tv[:, 1])              # SOMA y is up

    model = mujoco.MjModel.from_xml_path(str(args.asset_dir / str(slots["model_file"])))
    data = mujoco.MjData(model)
    data.qpos[:3], data.qpos[3:7] = slots["bind_root_pos"], slots["bind_root_quat"]
    for name, angle in zip(slots["bind_joint_names"], slots["bind_joint_qpos"]):
        data.qpos[model.jnt_qposadr[model.joint(str(name)).id]] = angle
    mujoco.mj_kinematics(model, data)
    fb = np.array([model.body(str(n)).id for n in slots["floor_body_names"]])
    up = data.xmat[fb].reshape(-1, 3, 3)[:, 2]   # the world z row of each body rotation
    floor = (data.xpos[fb, 2] + np.einsum("nj,nj->n", up, slots["floor_local_pos"])).min()
    r = slots["bind_world_pos"][:, 2] - floor

    names = slots["part_names"].tolist()
    if args.parts == "all":
        parts = names
    elif args.parts == "lower":
        parts = [n for n in names if n.endswith(LOWER)]
    else:
        parts = args.parts.split(",")
        if unknown := sorted(set(parts) - set(names)):
            raise SystemExit(f"--parts: no segment {unknown}; the segments are {sorted(names)}")
    chosen = np.isin(slots["part_ids"], [names.index(n) for n in parts])
    w = np.where(chosen, slots["point_costs"], 0.0).astype(np.float64)
    fit = float((w * r * h).sum() / (w * h * h).sum())
    extent = float(soma.get("robot_height_extent", soma["robot_height"]))
    rms = lambda H: float(np.sqrt((w * (r - H * h) ** 2).sum() / w.sum()))   # noqa: E731
    print(f"{args.asset_dir}: extent {extent:.4f} m (slot height rms {rms(extent) * 100:.2f} cm), "
          f"fit {fit:.4f} m (rms {rms(fit) * 100:.2f} cm), ratio {fit / extent:.4f}, {int((w > 0).sum())} slots "
          f"of --parts {args.parts}")
    if args.ratio is not None:
        fit = args.ratio * extent
        print(f"{args.asset_dir}: --ratio {args.ratio}: height {fit:.4f} m (rms {rms(fit) * 100:.2f} cm)")
    if args.dry_run:
        return
    soma["robot_height_extent"] = np.asarray(extent, dtype=np.float32)
    soma["robot_height"] = np.asarray(fit, dtype=np.float32)
    doc = DOC_RATIO.format(ratio=args.ratio) if args.ratio is not None else DOC_HEIGHT.format(
        parts=", ".join(sorted(parts)))
    soma["doc__robot_height"] = np.asarray(doc)
    soma["doc__robot_height_extent"] = np.asarray(DOC_EXTENT)
    np.savez_compressed(args.asset_dir / "soma_targets.npz", **soma)


if __name__ == "__main__":
    main()
