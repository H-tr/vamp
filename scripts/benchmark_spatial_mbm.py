#!/usr/bin/env python3
"""
End-to-end MotionBenchMaker (MBM) benchmark comparing VAMP spatial environment structures:
  - Primitives (analytical ground truth)
  - CAPT (Morton filter & CenterVox filter)
  - MVT (immutable 3-level sparse table, C++ port of claytonwramsey/mvtable::Mvt)
  - MutableMVT (mutable 3-level sparse table, C++ port of claytonwramsey/mvtable::MutableMvt)
  - FlatMVT (flattened 1-level index arithmetic + Morton buffer layout + SIMD hardware gather)
  - VoxelGrid (bit-packed 3D voxel occupancy map + 4x4x4 coarse mipmap)
  - DistanceGrid (ESDF with SIMD trilinear gather)

Also runs a per-robot voxel-width sweep across Panda, Fetch, UR5, and Baxter.
"""

import argparse
import json
import re
import tarfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

try:
    from yaml import CLoader as YamlLoader
except ImportError:
    from yaml import Loader as YamlLoader

import vamp
from vamp import pointcloud as vpc
from vamp.constants import POINT_RADIUS, ROBOT_FIRST_JOINT_LOCATIONS, ROBOT_MAX_RADII
from vamp.transformations import (
    euler_from_matrix,
    identity_matrix,
    quaternion_from_matrix,
    quaternion_matrix,
    translation_from_matrix,
    translation_matrix,
    )

# Joint lists per robot (matching resources/problem_tar_to_pkl_json.py)
ROBOT_JOINTS = {
    "panda": [f"panda_joint{i}" for i in range(1, 8)],
    "ur5": [
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "elbow_joint",
        "wrist_1_joint",
        "wrist_2_joint",
        "wrist_3_joint",
        ],
    "fetch": [
        "torso_lift_joint",
        "shoulder_pan_joint",
        "shoulder_lift_joint",
        "upperarm_roll_joint",
        "elbow_flex_joint",
        "forearm_roll_joint",
        "wrist_flex_joint",
        "wrist_roll_joint",
        ],
    "baxter": [
        "left_s0",
        "left_s1",
        "left_e0",
        "left_e1",
        "left_w0",
        "left_w1",
        "left_w2",
        "right_s0",
        "right_s1",
        "right_e0",
        "right_e1",
        "right_w0",
        "right_w1",
        "right_w2",
        ],
    }


def transform_from_yaml(tf):
    pos = translation_matrix(tf["position"])
    rot = quaternion_matrix(tf["orientation"])
    return np.dot(pos, rot)


def load_moveit_yaml_scene(data):
    objects = {"sphere": [], "cylinder": [], "box": []}
    for co in data["world"]["collision_objects"]:
        obj = {"name": co["id"]}
        base_pose = identity_matrix() if "pose" not in co else transform_from_yaml(co["pose"])
        primitive, prim_pose = co["primitives"][0], transform_from_yaml(co["primitive_poses"][0])
        pose = np.dot(base_pose, prim_pose)
        prim_type = primitive["type"]
        if prim_type == "sphere":
            obj["radius"] = primitive["dimensions"][0]
        elif prim_type == "cylinder":
            obj["length"] = primitive["dimensions"][0]
            obj["radius"] = primitive["dimensions"][1]
        elif prim_type == "box":
            obj["half_extents"] = [d / 2.0 for d in primitive["dimensions"]]
        else:
            raise RuntimeError(f"Unsupported primitive {prim_type}")
        obj["position"] = translation_from_matrix(pose).tolist()
        obj["orientation_euler_xyz"] = euler_from_matrix(pose)
        obj["orientation_quat_xyzw"] = quaternion_from_matrix(pose).tolist()
        objects[prim_type].append(obj)
    return objects


def load_moveit_yaml_request(data, joints):
    js = data["start_state"]["joint_state"]
    name_to_idx = {n: i for i, n in enumerate(js["name"])}
    start = [js["position"][name_to_idx[j]] for j in joints]
    gmap = {e["joint_name"]: e["position"] for e in data["goal_constraints"][0]["joint_constraints"]}
    goal = [gmap[j] for j in joints]
    return {"start": start, "goals": [goal]}


def load_mbm_problems(robot: str, max_per_family: int = 12):
    tar_path = Path(__file__).parent.parent / "resources" / robot / "problems.tar.bz2"
    joints = ROBOT_JOINTS[robot]
    vamp_module = getattr(vamp, robot)

    scenes = defaultdict(dict)
    requests = defaultdict(dict)
    pat = re.compile(r"problems/([^/]+)/(scene|request)(\d+)\.yaml$")

    with tarfile.open(tar_path, "r:bz2") as tf:
        for member in tf.getmembers():
            m = pat.search(member.name)
            if not m:
                continue
            fam, kind, idx = m.group(1), m.group(2), int(m.group(3))
            if kind == "scene":
                scenes[fam][idx] = member
            else:
                requests[fam][idx] = member

        out = {}
        for fam in sorted(scenes.keys()):
            prob_name = fam.replace(f"_{robot}", "")
            loaded = []
            for idx in sorted(scenes[fam].keys()):
                if idx not in requests[fam]:
                    continue
                sdata = yaml.load(tf.extractfile(scenes[fam][idx]), Loader = YamlLoader)
                rdata = yaml.load(tf.extractfile(requests[fam][idx]), Loader = YamlLoader)
                prob = load_moveit_yaml_scene(sdata)
                prob.update(load_moveit_yaml_request(rdata, joints))
                prob["problem"] = prob_name
                prob["index"] = idx

                env = vamp.problem_dict_to_vamp(prob)
                if vamp_module.validate(prob["start"], env) and vamp_module.validate(prob["goals"][0], env):
                    loaded.append(prob)
                    if len(loaded) >= max_per_family:
                        break
            if loaded:
                out[prob_name] = loaded
    return out


def compute_problem_sdf(problem, origin, spacing, shape):
    """Exact analytical signed distance field of MBM primitives on a regular lattice."""
    axes = [origin[i] + spacing * np.arange(shape[i], dtype = np.float32) for i in range(3)]
    gx, gy, gz = np.meshgrid(*axes, indexing = "ij")
    pts = np.stack([gx, gy, gz], axis = -1).reshape(-1, 3) # (N, 3)
    sdf = np.full(pts.shape[0], np.float32(1e6), dtype = np.float32)

    for s in problem["sphere"]:
        c = np.asarray(s["position"], dtype = np.float32)
        d = np.linalg.norm(pts - c, axis = -1) - np.float32(s["radius"])
        np.minimum(sdf, d, out = sdf)

    for b in problem["box"]:
        c = np.asarray(b["position"], dtype = np.float32)
        R = quaternion_matrix(b["orientation_quat_xyzw"])[:3, :3].astype(np.float32)
        h = np.asarray(b["half_extents"], dtype = np.float32)
        local = (pts - c) @ R
        q = np.abs(local) - h
        outside = np.linalg.norm(np.maximum(q, 0.0), axis = -1)
        inside = np.minimum(np.maximum(np.maximum(q[:, 0], q[:, 1]), q[:, 2]), 0.0)
        np.minimum(sdf, outside + inside, out = sdf)

    for cy in problem["cylinder"]:
        c = np.asarray(cy["position"], dtype = np.float32)
        R = quaternion_matrix(cy["orientation_quat_xyzw"])[:3, :3].astype(np.float32)
        local = (pts - c) @ R
        r = np.float32(cy["radius"])
        hl = np.float32(cy["length"] * 0.5)
        if problem["problem"] == "box":
            h = np.array([r, r, hl], dtype = np.float32)
            q = np.abs(local) - h
            outside = np.linalg.norm(np.maximum(q, 0.0), axis = -1)
            inside = np.minimum(np.maximum(np.maximum(q[:, 0], q[:, 1]), q[:, 2]), 0.0)
            np.minimum(sdf, outside + inside, out = sdf)
        else:
            # Capsule matching VAMP's add_capsule (cylinder body + spherical caps)
            dz = np.abs(local[:, 2]) - hl
            d_rad = np.hypot(local[:, 0], local[:, 1])
            d = np.hypot(d_rad, np.maximum(dz, 0.0)) - r
            np.minimum(sdf, d, out = sdf)

    return sdf.reshape(shape)


def benchmark_robot(
        robot: str, max_per_family: int, samples_per_object: int, filter_radius: float, n_val: int
    ):
    vamp_module, _, plan_settings, simp_settings = vamp.configure_robot_and_planner_with_kwargs(robot, "rrtc")
    sampler = vamp_module.halton()
    r_min, r_max = vamp_module.min_max_radii()

    filter_origin = np.asarray(ROBOT_FIRST_JOINT_LOCATIONS.get(robot, [0.0, 0.0, 0.0]), dtype = np.float32)
    filter_cull_radius = float(ROBOT_MAX_RADII.get(robot, 1.4))
    bbox_lo = (filter_origin - filter_cull_radius).tolist()
    bbox_hi = (filter_origin + filter_cull_radius).tolist()

    # Grid bounds covering the full reachable workspace of the robot (with generous margin)
    grid_lo = filter_origin - (filter_cull_radius + 0.25)
    grid_hi = filter_origin + (filter_cull_radius + 0.25)

    problems_by_fam = load_mbm_problems(robot, max_per_family = max_per_family)
    all_probs = [p for fam_probs in problems_by_fam.values() for p in fam_probs]
    print(
        f"\n=== Robot: {robot} | Families: {list(problems_by_fam.keys())} | Total valid problems: {len(all_probs)} ==="
        )

    rng = np.random.default_rng(42)
    dof = len(ROBOT_JOINTS[robot])
    val_cfgs = rng.uniform(-2.0, 2.0, size = (n_val, dof)).tolist()

    methods = [
        "Primitives",
        "CAPT_Morton",
        "MVT_Morton",
        "MutableMVT_Morton",
        "FlatMVT_Morton",
        "CAPT_CenterVox",
        "MVT_CenterVox",
        "FlatMVT_CenterVox",
        "VoxelGrid_2cm",
        "ESDF_2cm",
        "ESDF_4cm",
        ]
    records = {
        m: {
            "build_ms": [],
            "filter_ms": [],
            "mem_kb": [],
            "plan_us": [],
            "simp_us": [],
            "solved": 0,
            "total": 0,
            "agree": [],
            "n_pts": []
            }
        for m in methods
        }

    # Voxel width sweep records
    sweep_widths = [0.06, 0.08, 0.10, 0.12, 0.15, 0.20, 0.30, 0.50]
    sweep_mvt = {w: [] for w in sweep_widths}
    sweep_flat = {w: [] for w in sweep_widths}

    for pi, prob in enumerate(all_probs):
        start_q = prob["start"]
        goal_q = prob["goals"][0]

        # Ground truth primitives
        env_prim = vamp.problem_dict_to_vamp(prob)
        truth_valid = [vamp_module.validate(q, env_prim) for q in val_cfgs]

        # Sample point cloud once
        raw_pc = vpc.problem_to_pointcloud(prob, samples_per_object).astype(np.float32)

        # Morton filter
        morton_pts, morton_ns = vamp.filter_pointcloud(
            raw_pc, filter_radius, filter_cull_radius, filter_origin.tolist(), bbox_lo, bbox_hi, True
        )
        morton_arr = np.asarray(morton_pts, dtype = np.float32)

        # CenterVox filter (same voxel edge length = filter_radius)
        cvox_pts, cvox_ns = vamp.filter_pointcloud_centervox(
            raw_pc, filter_radius, filter_cull_radius, filter_origin.tolist(), bbox_lo, bbox_hi, True
        )
        cvox_arr = np.asarray(cvox_pts, dtype = np.float32)

        # Build each environment
        envs = {}

        envs["Primitives"] = (env_prim, 0.0, 0.0, 0.0, 0)

        e = vamp.Environment()
        bns = e.add_pointcloud(morton_arr, r_min, r_max, POINT_RADIUS)
        envs["CAPT_Morton"] = (
            e, bns / 1e6, morton_ns / 1e6, e.pointcloud_memory_used() / 1024.0, len(morton_arr)
            )

        e = vamp.Environment()
        bns = e.add_pointcloud(cvox_arr, r_min, r_max, POINT_RADIUS)
        envs["CAPT_CenterVox"] = (
            e, bns / 1e6, cvox_ns / 1e6, e.pointcloud_memory_used() / 1024.0, len(cvox_arr)
            )

        e = vamp.Environment()
        bns = e.add_mvt(morton_arr, 0.15, POINT_RADIUS)
        envs["MVT_Morton"] = (e, bns / 1e6, morton_ns / 1e6, e.mvt_memory_used() / 1024.0, len(morton_arr))

        e = vamp.Environment()
        bns = e.add_mutable_mvt(morton_arr, 0.15, POINT_RADIUS)
        envs["MutableMVT_Morton"] = (
            e, bns / 1e6, morton_ns / 1e6, e.mutable_mvt_memory_used() / 1024.0, len(morton_arr)
            )

        e = vamp.Environment()
        bns = e.add_flat_mvt(morton_arr, 0.15, POINT_RADIUS)
        envs["FlatMVT_Morton"] = (
            e, bns / 1e6, morton_ns / 1e6, e.flat_mvt_memory_used() / 1024.0, len(morton_arr)
            )

        e = vamp.Environment()
        bns = e.add_mvt(cvox_arr, 0.15, POINT_RADIUS)
        envs["MVT_CenterVox"] = (e, bns / 1e6, cvox_ns / 1e6, e.mvt_memory_used() / 1024.0, len(cvox_arr))

        e = vamp.Environment()
        bns = e.add_flat_mvt(cvox_arr, 0.15, POINT_RADIUS)
        envs["FlatMVT_CenterVox"] = (
            e, bns / 1e6, cvox_ns / 1e6, e.flat_mvt_memory_used() / 1024.0, len(cvox_arr)
            )

        # DistanceGrid (ESDF) & VoxelGrid at 2cm and 4cm
        for res, tag in [(0.02, "2cm"), (0.04, "4cm")]:
            shape = tuple(int(np.ceil((grid_hi[k] - grid_lo[k]) / res)) + 1 for k in range(3))
            sdf = compute_problem_sdf(prob, grid_lo, res, shape)
            occ = (sdf <= 0.0).astype(np.uint8)

            t0 = time.perf_counter()
            vg = vamp.VoxelGrid(
                occ,
                (grid_lo - 0.5 * res).tolist(),
                [res, res, res],
                False,
                0.0,
                )
            e_vg = vamp.Environment()
            e_vg.add_voxel_grid(vg)
            vg_ms = (time.perf_counter() - t0) * 1e3
            if f"VoxelGrid_{tag}" in methods:
                envs[f"VoxelGrid_{tag}"] = (
                    e_vg, vg_ms, 0.0, e_vg.voxel_grid_memory_used() / 1024.0, int(vg.num_occupied)
                    )

            t0 = time.perf_counter()
            # Use infinite workspace so robot links outside the local obstacle box aren't clipped
            dg = vamp.DistanceGrid(
                sdf,
                grid_lo.tolist(),
                [res, res, res],
                [[-np.inf, -np.inf, -np.inf]],
                [[np.inf, np.inf, np.inf]],
                )
            e_dg = vamp.Environment()
            e_dg.add_distance_grid(dg)
            dg_ms = (time.perf_counter() - t0) * 1e3
            envs[f"ESDF_{tag}"] = (
                e_dg, dg_ms, 0.0, e_dg.distance_grid_memory_used() / 1024.0, int(np.prod(shape))
                )

        for m in methods:
            env_m, build_ms, filter_ms, mem_kb, n_pts = envs[m]
            rec = records[m]
            rec["build_ms"].append(build_ms)
            rec["filter_ms"].append(filter_ms)
            rec["mem_kb"].append(mem_kb)
            rec["n_pts"].append(n_pts)
            rec["total"] += 1

            if vamp_module.validate(start_q, env_m) and vamp_module.validate(goal_q, env_m):
                sampler.reset()
                res_plan = vamp_module.rrtc(start_q, goal_q, env_m, plan_settings, sampler)
                if bool(res_plan.path):
                    res_simp = vamp_module.simplify(res_plan.path, env_m, simp_settings, sampler)
                    rec["solved"] += 1
                    rec["plan_us"].append(res_plan.nanoseconds / 1e3)
                    rec["simp_us"].append(res_simp.nanoseconds / 1e3)

            if n_val > 0 and pi < 15:
                mv = [vamp_module.validate(q, env_m) for q in val_cfgs]
                agree = 100.0 * sum(a == b for a, b in zip(mv, truth_valid)) / n_val
                rec["agree"].append(agree)

        # Voxel-width sweep on first 25 problems per robot
        if pi < 25:
            for w in sweep_widths:
                em = vamp.Environment()
                em.add_mvt(cvox_arr, w, POINT_RADIUS)
                if vamp_module.validate(start_q, em) and vamp_module.validate(goal_q, em):
                    sampler.reset()
                    rp = vamp_module.rrtc(start_q, goal_q, em, plan_settings, sampler)
                    if bool(rp.path):
                        sweep_mvt[w].append(rp.nanoseconds / 1e3)

                ef = vamp.Environment()
                ef.add_flat_mvt(cvox_arr, w, POINT_RADIUS)
                if vamp_module.validate(start_q, ef) and vamp_module.validate(goal_q, ef):
                    sampler.reset()
                    rp = vamp_module.rrtc(start_q, goal_q, ef, plan_settings, sampler)
                    if bool(rp.path):
                        sweep_flat[w].append(rp.nanoseconds / 1e3)

    # Print summary table
    print(
        f"{'Method':<18} {'Build(ms)':>10} {'Filt(ms)':>9} {'Mem(KB)':>10} {'PlanMed(us)':>12} {'PlanAvg(us)':>12} {'SimpMed(us)':>12} {'Solved':>9} {'Agree(%)':>9}"
        )
    summary = {}
    for m in methods:
        rec = records[m]
        b_med = float(np.median(rec["build_ms"])) if rec["build_ms"] else 0.0
        f_med = float(np.median(rec["filter_ms"])) if rec["filter_ms"] else 0.0
        mem_med = float(np.median(rec["mem_kb"])) if rec["mem_kb"] else 0.0
        p_med = float(np.median(rec["plan_us"])) if rec["plan_us"] else 0.0
        p_avg = float(np.mean(rec["plan_us"])) if rec["plan_us"] else 0.0
        s_med = float(np.median(rec["simp_us"])) if rec["simp_us"] else 0.0
        ag = float(np.mean(rec["agree"])) if rec["agree"] else 0.0
        solved_str = f"{rec['solved']}/{rec['total']}"
        print(
            f"{m:<18} {b_med:>10.2f} {f_med:>9.2f} {mem_med:>10.1f} {p_med:>12.1f} {p_avg:>12.1f} {s_med:>12.1f} {solved_str:>9} {ag:>9.2f}"
            )
        summary[m] = {
            "build_ms_median": b_med,
            "filter_ms_median": f_med,
            "mem_kb_median": mem_med,
            "plan_us_median": p_med,
            "plan_us_mean": p_avg,
            "simp_us_median": s_med,
            "solved": rec["solved"],
            "total": rec["total"],
            "agree_pct": ag,
            "median_n_pts": float(np.median(rec["n_pts"])) if rec["n_pts"] else 0.0,
            }

    print(f"\nVoxel-width sweep ({robot}, median RRTC plan time in us):")
    print("  width(m): " + "  ".join(f"{w:>7.2f}" for w in sweep_widths))
    print(
        "  MVT (us): " +
        "  ".join(f"{(np.median(sweep_mvt[w]) if sweep_mvt[w] else 0):>7.1f}" for w in sweep_widths)
        )
    print(
        "  Flat(us): " +
        "  ".join(f"{(np.median(sweep_flat[w]) if sweep_flat[w] else 0):>7.1f}" for w in sweep_widths)
        )

    return {
        "summary": summary,
        "voxel_width_sweep": {
            str(w): {
                "mvt_med_us": float(np.median(sweep_mvt[w])) if sweep_mvt[w] else 0.0,
                "flat_med_us": float(np.median(sweep_flat[w])) if sweep_flat[w] else 0.0,
                }
            for w in sweep_widths
            },
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robots", nargs = "+", default = ["panda", "fetch", "ur5", "baxter"])
    ap.add_argument("--max-per-family", type = int, default = 12)
    ap.add_argument("--samples-per-object", type = int, default = 5000)
    ap.add_argument("--filter-radius", type = float, default = 0.02)
    ap.add_argument("--n-val", type = int, default = 200)
    ap.add_argument("--out", type = str, default = "build/mbm_benchmark_results.json")
    args = ap.parse_args()

    all_results = {}
    for robot in args.robots:
        all_results[robot] = benchmark_robot(
            robot,
            max_per_family = args.max_per_family,
            samples_per_object = args.samples_per_object,
            filter_radius = args.filter_radius,
            n_val = args.n_val,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    out_path.write_text(json.dumps(all_results, indent = 2))
    print(f"\nSaved full JSON results to {out_path}")


if __name__ == "__main__":
    main()
