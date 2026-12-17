#!/usr/bin/env python3
"""Render clips of a ``roto run`` as videos: the robot beside the source points it tracked.

    MUJOCO_GL=egl uv run --with pyopengl --with imageio-ffmpeg python tools/render_clip.py OUT STEM ... \\
        --bvh-root BVH_ROOT [--stems FILE] [--video-dir DIR] [--robot ROBOT] [--soma-rig RIG] [--size WxH]
        [--azimuth DEG] [--elevation DEG] [--distance M] [--look-z M] [--offset M] [--slow N] [--tile PX] [--crf N]
        [--workers N] [--redo]

OUT is the directory of ``roto run``; a STEM is ``<date>__<key>`` and --stems FILE lists more of them, one per line.
Each clip becomes DIR/<stem>.mp4 (DIR defaults to OUT/video) at the frame rate of the clip over --slow, and
DIR/<stem>.jpg, a sheet of at most 12 of its frames, evenly spaced, four to a row, each --tile pixels wide
(default 640). A clip whose two files exist is skipped unless --redo is given. --workers N renders in N processes,
each with its share of the stems. A frame
shows the robot's visual meshes at ``qpos`` of OUT/<date>/<key>.npz on a checker floor of 0.5 m squares at z = 0 and,
--offset metres to its right on the screen, what the solver tracked: the slot points of the source at
the robot's scale (blue) and the source toe and ankle joints (orange), from the clip of BVH_ROOT. --offset 0 draws
the points on the robot. Without --bvh-root the robot stands alone. The camera keeps its direction and follows the
root, smoothed over one second, at the height --look-z. --distance, --look-z and --offset default to 2.1, 0.52 and
0.63 times the height of the robot's bind pose (3.6, 0.9 and 1.1 m on the T800 Pro); --look-z 0.1 with --distance
1.6 and --elevation 0 is a close view of the feet on the ground.

The roto environment holds MuJoCo without an OpenGL binding: ``--with pyopengl`` adds it, and MUJOCO_GL=egl renders
without a display. The encoder is the ``ffmpeg`` on the PATH or the one of imageio-ffmpeg. Run it from the checkout.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

import roto
from roto.datasets import soma

BLUE, ORANGE = np.array([0.25, 0.55, 1.0, 1.0], dtype=np.float32), np.array([1.0, 0.55, 0.1, 1.0], dtype=np.float32)


def scene_model(model_path: Path, width: int, height: int) -> mujoco.MjModel:
    """The robot model with a checker floor at z = 0 that collides with nothing and an offscreen buffer of the size."""
    spec = mujoco.MjSpec.from_file(str(model_path))
    spec.add_texture(name="render_grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, width=256, height=256, rgb1=[0.62, 0.66, 0.72],
                     rgb2=[0.48, 0.52, 0.58])
    mat = spec.add_material(name="render_grid", texrepeat=[1, 1], texuniform=True, reflectance=0.0)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "render_grid"
    spec.worldbody.add_geom(name="render_floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                            material="render_grid", contype=0, conaffinity=0, group=1)
    spec.worldbody.add_light(type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, dir=[0.2, 0.3, -1], castshadow=False)
    spec.visual.headlight.ambient = [0.45, 0.45, 0.45]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = width, height
    return spec.compile()


def ffmpeg_exe() -> str:
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
        except ImportError as e:
            raise SystemExit("no ffmpeg on the PATH: run with `uv run --with imageio-ffmpeg`") from e
        exe = imageio_ffmpeg.get_ffmpeg_exe()
    return exe


def add_spheres(scene: mujoco.MjvScene, points: np.ndarray, radius: float, rgba: np.ndarray) -> None:
    for p in points:
        if scene.ngeom >= scene.maxgeom:
            return
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, radius),
                            np.asarray(p, dtype=np.float64), np.eye(3).ravel(), rgba)
        scene.ngeom += 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("stem", nargs="*")
    ap.add_argument("--stems", type=Path, help="a file of more stems, one per line")
    ap.add_argument("--bvh-root", type=Path, help="draw the source points of the clips of this tree")
    ap.add_argument("--video-dir", type=Path)
    ap.add_argument("--robot", default="assets/t800pro")
    ap.add_argument("--soma-rig", type=Path, default=soma.RIG)
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--azimuth", type=float, default=135.0)
    ap.add_argument("--elevation", type=float, default=-12.0)
    ap.add_argument("--distance", type=float, help="m, the camera from the point it looks at")
    ap.add_argument("--look-z", type=float, help="m, the height the camera looks at")
    ap.add_argument("--offset", type=float, help="m, the source to the right of the robot; 0: on it")
    ap.add_argument("--slow", type=float, default=1.0, help="play this many times slower")
    ap.add_argument("--tile", type=int, default=640, help="pixels, the width of a frame on the sheet")
    ap.add_argument("--crf", type=int, default=20, help="x264 quality: larger is smaller and coarser")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--redo", action="store_true", help="render the clips whose files exist again")
    args = ap.parse_args()
    stems = list(args.stem)
    if args.stems is not None:
        stems += [ln.strip() for ln in args.stems.read_text().splitlines() if ln.strip()]
    if not stems:
        ap.error("no stem")
    width, height = (int(x) for x in args.size.lower().split("x"))
    video_dir = args.video_dir or args.out / "video"
    video_dir.mkdir(parents=True, exist_ok=True)
    exe = ffmpeg_exe()
    if not args.redo:
        stems = [s for s in stems if not ((video_dir / f"{s}.mp4").is_file() and (video_dir / f"{s}.jpg").is_file())]
    if args.workers > 1 and len(stems) > 1:
        # one process per share: each makes its own OpenGL context
        shared = [a for a in sys.argv[1:] if a not in args.stem]
        for flag in ("--stems", "--workers"):
            if flag in shared:
                i = shared.index(flag)
                del shared[i:i + 2]
        with tempfile.TemporaryDirectory() as tmp:
            procs = []
            for k in range(min(args.workers, len(stems))):
                part = Path(tmp) / f"stems_{k}.txt"
                part.write_text("".join(s + "\n" for s in stems[k::args.workers]))
                procs.append(subprocess.Popen([sys.executable, sys.argv[0], *shared, "--stems", str(part)]))
            failed = sum(p.wait() != 0 for p in procs)
        if failed:
            raise SystemExit(f"{failed} of {len(procs)} render processes failed")
        return

    robot = roto.load_robot(args.robot)
    tall = float(np.ptp(np.asarray(robot.slots["bind_world_pos"])[:, 2]))   # the height of the bind pose
    for name, factor in (("distance", 2.1), ("look_z", 0.52), ("offset", 0.63)):
        if getattr(args, name) is None:
            setattr(args, name, factor * tall)
    model = scene_model(robot.model_path, width, height)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height, width, max_geom=4000)
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[1] = opt.geomgroup[2] = 1    # the visual meshes; group 3 holds the collision hulls
    cam = mujoco.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = args.azimuth, args.elevation, args.distance
    az = np.deg2rad(args.azimuth)
    right = np.array([np.sin(az), -np.cos(az), 0.0])   # screen right of a camera that looks along (cos az, sin az)

    for stem in stems:
        date, key = stem.split("__", 1)
        npz = args.out / date / f"{key}.npz"
        if not npz.is_file():
            print(f"{stem}: no {npz}")
            continue
        clip = np.load(npz)
        q, fps = clip["qpos"].astype(np.float64), float(clip["fps"])
        src = None
        if args.bvh_root is not None:
            bvh = args.bvh_root / date / f"{key}.bvh"
            if bvh.is_file():
                src = soma.load_clip(bvh, robot, args.soma_rig).source
            else:
                print(f"{stem}: no {bvh}, the robot alone")
        shift = args.offset * right if src is not None else np.zeros(3)
        n = max(1, round(fps))                         # one second of frames for the camera path
        pad = np.pad(q[:, :2], ((n // 2, n - 1 - n // 2), (0, 0)), mode="edge")
        centre = np.stack([np.convolve(pad[:, i], np.ones(n) / n, mode="valid") for i in range(2)], axis=1)
        mp4 = video_dir / f"{stem}.mp4"
        enc = subprocess.Popen(
            [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-framerate", f"{fps / args.slow:.6g}", "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-crf", str(args.crf), str(mp4)], stdin=subprocess.PIPE)
        for t in range(len(q)):
            data.qpos[:] = q[t]
            mujoco.mj_kinematics(model, data)
            mujoco.mj_camlight(model, data)
            cam.lookat[:] = [*(centre[t] + 0.5 * shift[:2]), args.look_z]
            renderer.update_scene(data, cam, opt)
            if src is not None and t < len(src.targets):
                add_spheres(renderer.scene, src.targets[t] + shift, 0.012, BLUE)
                add_spheres(renderer.scene, np.concatenate([src.toe[t], src.heel[t]]) + shift, 0.022, ORANGE)
            enc.stdin.write(renderer.render().tobytes())
        enc.stdin.close()
        if enc.wait() != 0:
            raise SystemExit(f"{stem}: ffmpeg failed")
        every = max(1, -(-len(q) // 12))                # 12 frames at most, evenly spaced, on one sheet
        subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(mp4), "-vf",
                        f"select=not(mod(n\\,{every})),scale={args.tile}:-2,tile=4x3", "-frames:v", "1", "-q:v", "3",
                        str(mp4.with_suffix(".jpg"))], check=True)
        print(f"{mp4}: {len(q)} frames, {len(q) / fps * args.slow:.1f} s; {mp4.with_suffix('.jpg').name}: every "
              f"{every} frames")


if __name__ == "__main__":
    main()
