#!/usr/bin/env python3
"""Write the retarget model of the EngineAI T800 Pro from the upstream robot description.

    build_t800pro_model.py UPSTREAM_DIR ASSET_DIR [--fist FIST_JSON]

UPSTREAM_DIR is ``assets/resource/robot/t800pro`` of a checkout of engineai-robotics/engineai_robotics_native_sdk
(``xml/serial_t800pro.xml`` with its includes, ``meshes/*.obj``, ``urdf/serial_t800pro.urdf``). The script writes
into ASSET_DIR:

- ``t800pro_retarget.xml``: one MJCF file, the includes of the upstream model merged, with
  - ``meshdir="meshes/"`` and the mesh assets only (no textures and materials: the visual geoms take one grey);
  - no light, sites, actuators, sensors and keyframes;
  - no finger joints: each finger body is a rigid child of its parent, turned about its joint axis by its angle of
    FIST_JSON (default ASSET_DIR/fist_fingers.json; every finger joint lies at its body origin and every angle must
    lie in the joint's MJCF range);
  - every other joint, body, inertial, visual geom and collision geom as upstream;
- ``meshes/``: the OBJ files of the mesh assets, unmodified copies;
- ``urdf/serial_t800pro.urdf``: the upstream URDF (the source of tools/write_urdf_limits.py), unmodified but for
  the ``<limit velocity>`` of the joints in ASSET_DIR/limit_overrides.json (``{"velocity": {joint: rad/s}}``), where
  that file exists: limits the robot's operator gives in place of upstream values.

The model then has a free root joint and 29 hinges: legs 6 + 6, waist 1 (yaw), arms 7 + 7, head 2. The other tools
of an asset build run after this one (assets/t800pro/README.md).
"""
import argparse
import json
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

FINGERS = ("THUMB", "INDEX", "MIDDLE")
HEADER = ("<!-- EngineAI T800 Pro retarget model of roto, from engineai_robotics_native_sdk "
          "(assets/resource/robot/t800pro/xml/serial_t800pro.xml and its includes) without its light, sites, "
          "actuators, sensors, textures and materials, meshes in meshes/. The 14 finger joints are frozen at the "
          "angles of fist_fingers.json (tools/build_t800pro_model.py). -->\n")


def expand_includes(el: ET.Element, base: Path) -> None:
    """Replace every <include file> below ``el`` by the children of the root of that file (relative to ``base``)."""
    for parent in list(el.iter()):
        for i, child in enumerate(list(parent)):
            if child.tag != "include":
                continue
            sub = ET.parse(base / child.get("file")).getroot()
            expand_includes(sub, base)
            at = list(parent).index(child)
            parent.remove(child)
            for k, c in enumerate(list(sub)):
                parent.insert(at + k, c)


def override_velocity(urdf: str, joint: str, velocity: float) -> str:
    """The URDF text with the ``<limit velocity>`` of ``joint`` set to ``velocity`` (rad/s), nothing else changed."""
    block = re.search(rf'<joint name="{re.escape(joint)}".*?</joint>', urdf, flags=re.S)
    if block is None:
        raise SystemExit(f"limit_overrides.json: the URDF has no joint {joint}")
    new, n = re.subn(r'(<limit\b[^>]*\bvelocity=")[^"]*(")', rf"\g<1>{velocity:g}\g<2>", block.group(0))
    if n != 1:
        raise SystemExit(f"limit_overrides.json: joint {joint} has no <limit velocity>")
    return urdf[:block.start()] + new + urdf[block.end():]


def fmt(v) -> str:
    return " ".join(f"{x:.10g}" for x in v)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("upstream_dir", type=Path)
    ap.add_argument("asset_dir", type=Path)
    ap.add_argument("--fist", type=Path, help="finger joint angles, rad (default: ASSET_DIR/fist_fingers.json)")
    args = ap.parse_args()
    xml_dir = args.upstream_dir / "xml"
    root = ET.parse(xml_dir / "serial_t800pro.xml").getroot()
    expand_includes(root, xml_dir)
    angles = json.loads((args.fist or args.asset_dir / "fist_fingers.json").read_text())

    root.find("compiler").set("meshdir", "meshes/")
    for tag in ("actuator", "sensor", "keyframe", "contact", "equality", "tendon"):
        for el in root.findall(tag):
            if tag in ("equality", "tendon") and len(el):
                raise SystemExit(f"the upstream model has <{tag}> elements")
            root.remove(el)

    asset = root.find("asset")
    (args.asset_dir / "meshes").mkdir(parents=True, exist_ok=True)
    for el in list(asset):
        if el.tag != "mesh":
            asset.remove(el)
            continue
        src = (xml_dir / el.get("file")).resolve()
        shutil.copyfile(src, args.asset_dir / "meshes" / src.name)
        el.set("file", src.name)
    (args.asset_dir / "urdf").mkdir(exist_ok=True)
    urdf = (args.upstream_dir / "urdf" / "serial_t800pro.urdf").read_text()
    overrides = args.asset_dir / "limit_overrides.json"
    for joint, velocity in (json.loads(overrides.read_text())["velocity"] if overrides.is_file() else {}).items():
        urdf = override_velocity(urdf, joint, velocity)
    (args.asset_dir / "urdf" / "serial_t800pro.urdf").write_text(urdf)

    used = set()
    for parent in root.iter():
        for child in list(parent):
            if child.tag in ("light", "site", "camera"):
                parent.remove(child)
            elif child.tag == "geom" and child.get("material") is not None:
                del child.attrib["material"]
                child.set("rgba", "0.7 0.7 0.7 1")
    for body in root.iter("body"):
        for j in body.findall("joint"):
            name = j.get("name")
            if not any(f"_{f}_" in name for f in FINGERS):
                continue
            if np.any(np.array(j.get("pos", "0 0 0").split(), float)) or name not in angles:
                raise SystemExit(f"{name}: off its body origin or without an angle in the fist file")
            lo, hi = (float(x) for x in j.get("range").split())
            if not lo - 1e-9 <= angles[name] <= hi + 1e-9:
                raise SystemExit(f"{name}: the angle {angles[name]} is outside its range [{lo}, {hi}]")
            q = np.array(body.get("quat", "1 0 0 0").split(), float)
            r = np.zeros(4)
            mujoco.mju_axisAngle2Quat(r, np.array(j.get("axis").split(), float), angles[name])
            mujoco.mju_mulQuat(q, q.copy(), r)
            body.set("quat", fmt(q))
            body.remove(j)
            used.add(name)
    if set(angles) != used:
        raise SystemExit(f"fist file: angles of no finger joint: {sorted(set(angles) - used)}")

    ET.indent(root, space="  ")
    out = args.asset_dir / "t800pro_retarget.xml"
    out.write_text(HEADER + ET.tostring(root, encoding="unicode") + "\n")
    model = mujoco.MjModel.from_xml_path(str(out))
    hinges = int(np.sum(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE))
    print(f"{out}: {model.nbody - 1} bodies, {hinges} hinges, nq {model.nq}, {len(used)} finger joints frozen, "
          f"{model.nmesh} meshes, mass {model.body_subtreemass[1]:.2f} kg")


if __name__ == "__main__":
    main()
