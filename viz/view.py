"""A run recorded by `legged --record` to a Rerun recording with its layout."""

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import rerun as rr
import rerun.blueprint as rrb

ROOT = Path(__file__).resolve().parent.parent
SCENE = ROOT / "third_party/mujoco_menagerie/unitree_go1/scene.xml"
VISUAL_GROUP = 2
PLAN_DT = 0.01  # s between planned poses
TIMELINE = "time"

FOOT_COLOUR = {
    "FR": (240, 90, 90),
    "FL": (90, 170, 255),
    "RR": (255, 190, 70),
    "RL": (110, 220, 130),
}
FEET = tuple(FOOT_COLOUR)
COLOURS = np.array(list(FOOT_COLOUR.values()), dtype=np.uint8)
ESTIMATE = (255, 140, 0)
TRUTH = (225, 225, 235)
FORCE = (255, 255, 120)
GOAL = (80, 230, 120)
FLOOR = (70, 70, 75)
FLOOR_STEP = 0.25  # m between floor lines
FLOOR_MARGIN = 3.0  # m of floor around the robot's path
FORCE_SCALE = 0.002  # m of arrow per N
LIGHTEN = 0.45  # share of white mixed into the model's dark materials
FORCE_WINDOW = 2.0  # s of foot force shown


def foot_positions(
    model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray
) -> np.ndarray:
    data.qpos[:] = qpos
    mujoco.mj_kinematics(model, data)
    return np.array([data.site(name).xpos for name in FEET])


def future_plan(frame: np.void) -> np.ndarray:
    """Planned poses from the frame's time on; empty without a plan."""
    times = frame["plan_t0"] + PLAN_DT * np.arange(len(frame["plan_qpos"]))
    return frame["plan_qpos"][times >= frame["t"] - 1e-9]


def visual_geoms(model: mujoco.MjModel) -> np.ndarray:
    mesh = model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
    return np.flatnonzero(mesh & (model.geom_group == VISUAL_GROUP))


def mesh_triangles(model: mujoco.MjModel, geom: int) -> np.ndarray:
    """Corners of every face in the mesh's own frame, faces x 3 x 3."""
    mesh = model.mesh(model.geom_dataid[geom])
    vertices = model.mesh_vert[mesh.vertadr[0] :]
    first = mesh.faceadr[0]
    return vertices[model.mesh_face[first : first + mesh.facenum[0]]]


def log_meshes(model: mujoco.MjModel) -> None:
    for geom in visual_geoms(model):
        # One vertex per corner, so each face keeps its own normal.
        corners = mesh_triangles(model, geom)
        edges = corners[:, 1:] - corners[:, :1]
        normals = np.cross(edges[:, 0], edges[:, 1])
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        normals /= np.where(length > 0, length, 1.0)
        rgb = model.mat_rgba[model.geom_matid[geom], :3]
        rr.log(
            f"world/robot/{geom}",
            rr.Mesh3D(
                vertex_positions=corners.reshape(-1, 3),
                vertex_normals=np.repeat(normals, 3, axis=0),
                albedo_factor=[*(LIGHTEN + (1 - LIGHTEN) * rgb), 1.0],
            ),
            static=True,
        )


def trunk_box(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """Centre and half sizes of the trunk meshes, in the trunk frame."""
    points = []
    for geom in visual_geoms(model):
        if model.geom_bodyid[geom] == model.body("trunk").id:
            rotation = np.zeros(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
            vertices = mesh_triangles(model, geom).reshape(-1, 3)
            turned = vertices @ rotation.reshape(3, 3).T
            points.append(turned + model.geom_pos[geom])
    corners = np.concatenate(points)
    low, high = corners.min(axis=0), corners.max(axis=0)
    return (low + high) / 2, (high - low) / 2


def floor_lines(path: np.ndarray) -> np.ndarray:
    low = np.floor((path.min(axis=0) - FLOOR_MARGIN) / FLOOR_STEP)
    high = np.ceil((path.max(axis=0) + FLOOR_MARGIN) / FLOOR_STEP)
    xs, ys = (np.arange(a, b + 1) for a, b in zip(low, high, strict=True))
    lines = [[(x, low[1], 0), (x, high[1], 0)] for x in xs]
    lines += [[(low[0], y, 0), (high[0], y, 0)] for y in ys]
    return FLOOR_STEP * np.array(lines)


def log_static(model: mujoco.MjModel, frames: np.ndarray) -> None:
    log_meshes(model)
    centre, half = trunk_box(model)
    series = {
        f"{plot}/{name}": rr.SeriesLines(names=name, colors=colour)
        for plot in ("height", "drift")
        for name, colour in (("true", TRUTH), ("estimated", ESTIMATE))
    } | {
        f"force/{foot}": rr.SeriesLines(names=foot, colors=colour)
        for foot, colour in FOOT_COLOUR.items()
    }
    world = {
        "world": rr.ViewCoordinates.RIGHT_HAND_Z_UP,
        "world/floor": rr.LineStrips3D(
            floor_lines(frames["qpos"][:, :2]), colors=FLOOR, radii=0.001
        ),
        "world/goal": rr.Points3D(
            frames["goal"][:1], colors=GOAL, radii=0.03, labels="target"
        ),
        "world/estimate": rr.Boxes3D(
            centers=[centre],
            half_sizes=[half],
            colors=ESTIMATE,
            radii=0.002,
            fill_mode=rr.components.FillMode.MajorWireframe,
        ),
    }
    for path, entity in (world | series).items():
        rr.log(path, entity, static=True)


def log_columns(path: str, times: np.ndarray, columns: object) -> None:
    time = rr.TimeColumn(TIMELINE, duration=times)
    rr.send_columns(path, indexes=[time], columns=columns)


def log_base(name: str, times: np.ndarray, base: np.ndarray, start) -> None:
    drift = np.linalg.norm(base[:, :2] - start, axis=1)
    for plot, metres in (("height", base[:, 2]), ("drift", drift)):
        columns = rr.Scalars.columns(scalars=100 * metres)
        log_columns(f"{plot}/{name}", times, columns)


def log_feet(feet: np.ndarray, frame: np.void, plan: list[np.ndarray]) -> None:
    held = frame["contact"] == 1.0
    up = FORCE_SCALE * frame["foot_force"][:, None] * [0.0, 0.0, 1.0]
    rr.set_time(TIMELINE, duration=frame["t"])
    rr.log(
        "world/force",
        rr.Arrows3D(origins=feet, vectors=up, colors=FORCE, radii=0.004),
    )
    rr.log(
        "world/planted",
        rr.Points3D(feet[held], colors=COLOURS[held], radii=0.026),
    )
    if plan:
        paths = np.array(plan).transpose(1, 0, 2)
        rr.log(
            "world/plan", rr.LineStrips3D(paths, colors=COLOURS, radii=0.004)
        )


def log_run(model: mujoco.MjModel, frames: np.ndarray) -> None:
    data = mujoco.MjData(model)
    times, qpos = frames["t"], frames["qpos"]
    places, turns = [], []
    for frame in frames:
        plan = [foot_positions(model, data, q) for q in future_plan(frame)]
        log_feet(foot_positions(model, data, frame["qpos"]), frame, plan)
        places.append(data.geom_xpos.copy())
        turns.append(data.geom_xmat.copy())
    for geom in visual_geoms(model):
        pose = rr.Transform3D.columns(
            translation=np.array(places)[:, geom],
            mat3x3=np.array(turns)[:, geom],
        )
        log_columns(f"world/robot/{geom}", times, pose)
    ground = rr.Transform3D.columns(translation=qpos[:, :3] * [1, 1, 0])
    log_columns("world/trunk", times, ground)
    for foot, force in zip(FEET, frames["foot_force"].T, strict=True):
        log_columns(f"force/{foot}", times, rr.Scalars.columns(scalars=force))
    log_base("true", times, qpos, qpos[0, :2])
    known = np.isfinite(frames["base_estimate"]).all(axis=1)
    base = frames["base_estimate"][known]
    log_base("estimated", times[known], base, qpos[0, :2])
    pose = rr.Transform3D.columns(
        translation=base[:, :3], quaternion=np.roll(base[:, 3:], -1, axis=1)
    )
    log_columns("world/estimate", times[known], pose)


def blueprint() -> rrb.Blueprint:
    # Seen from the trunk's ground position, so the camera moves with it.
    robot = rrb.Spatial3DView(
        origin="/world/trunk",
        contents="/world/**",
        name="true robot, estimated trunk (orange), planned foot paths",
        eye_controls=rrb.EyeControls3D(
            position=[0.55, -0.85, 0.45],
            look_target=[0.0, 0.0, 0.17],
            eye_up=[0, 0, 1],
        ),
        line_grid=False,
    )
    edge = rrb.TimeRangeBoundary.cursor_relative
    window = rrb.VisibleTimeRange(
        TIMELINE, start=edge(seconds=-FORCE_WINDOW), end=edge()
    )
    plots = rrb.Vertical(
        rrb.TimeSeriesView(origin="/height", name="trunk height, cm"),
        rrb.TimeSeriesView(origin="/drift", name="distance from start, cm"),
        rrb.TimeSeriesView(
            origin="/force", name="foot force, N", time_ranges=window
        ),
    )
    return rrb.Blueprint(
        rrb.Horizontal(robot, plots, column_shares=[68, 32]),
        rrb.TimePanel(state="collapsed", timeline=TIMELINE, loop_mode="all"),
        collapse_panels=True,
    )


def convert(run: Path, out: Path) -> None:
    frames = np.load(run)
    frames = frames[np.isfinite(frames["t"])]
    if len(frames) == 0:
        msg = f"{run} has no frames"
        raise ValueError(msg)
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    rr.init("legged", strict=True)
    rr.save(out, default_blueprint=blueprint())
    log_static(model, frames)
    log_run(model, frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="file from legged --record")
    parser.add_argument("--no-open", action="store_true")
    args = parser.parse_args()
    out = args.run.with_suffix(".rrd")
    convert(args.run, out)
    print(out)
    if not args.no_open:
        subprocess.run([sys.executable, "-m", "rerun", out], check=True)


if __name__ == "__main__":
    main()
