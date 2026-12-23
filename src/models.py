"""A feature-matching baseline for relative camera pose."""

import itertools
import os
import shutil
import sqlite3
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .data import load_image


@dataclass(frozen=True)
class ImageFeatures:
    points: np.ndarray
    descriptors: np.ndarray | None
    focal_length: float


@dataclass(frozen=True)
class RelativePose:
    rotation: np.ndarray
    translation_direction: np.ndarray
    matches: int
    inliers: int


def extract_features(path):
    """Detect SIFT features and normalize points using approximate intrinsics."""
    image, _ = load_image(path)
    height, width = image.shape
    focal_length = float(max(height, width))
    keypoints, descriptors = cv2.SIFT_create(nfeatures=3000).detectAndCompute(image, None)
    pixels = np.array([point.pt for point in keypoints], dtype=np.float64).reshape(-1, 2)
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    return ImageFeatures((pixels - center) / focal_length, descriptors, focal_length)


def estimate_relative_pose(first, second):
    """Estimate the transform from the first camera to the second, up to scale."""
    if first.descriptors is None or second.descriptors is None:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    neighbors = matcher.knnMatch(first.descriptors, second.descriptors, k=2)
    matches = [pair[0] for pair in neighbors
               if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance]
    # Require enough matches to estimate a pose robustly above the five-point minimum.
    if len(matches) < 8:
        return None

    points1 = first.points[[match.queryIdx for match in matches]]
    points2 = second.points[[match.trainIdx for match in matches]]
    camera_matrix = np.eye(3)
    essential, mask = cv2.findEssentialMat(
        points1, points2, camera_matrix, method=cv2.RANSAC,
        prob=0.999, threshold=1.5 / min(first.focal_length, second.focal_length),
    )
    if essential is None or essential.shape != (3, 3):
        return None

    inliers, rotation, translation, _ = cv2.recoverPose(
        essential, points1, points2, camera_matrix, mask=mask,
    )
    if inliers < 8:
        return None
    return RelativePose(rotation, translation.ravel(), len(matches), inliers)


def predict_dataset(image_names, image_dir):
    """Cluster a dataset by verified matches and chain relative poses."""
    names = sorted(image_names)
    features = {name: extract_features(image_dir / name) for name in names}
    edges = {name: [] for name in names}
    for first, second in combinations(names, 2):
        pose = estimate_relative_pose(features[first], features[second])
        if pose is None or pose.inliers < 15 or pose.inliers / pose.matches < 0.25:
            continue
        rotation, direction = pose.rotation, pose.translation_direction
        edges[first].append((second, pose.inliers, rotation, direction))
        edges[second].append((first, pose.inliers, rotation.T, -rotation.T @ direction))

    predictions = {}
    cluster = 0
    for root in names:
        if root in predictions:
            continue
        if not edges[root]:
            predictions[root] = ("outliers", np.full((3, 3), np.nan), np.full(3, np.nan))
            continue

        cluster += 1
        scene = f"cluster{cluster}"
        predictions[root] = (scene, np.eye(3), np.zeros(3))
        frontier = []

        def enqueue(source):
            for target, inliers, rotation, direction in edges[source]:
                if target not in predictions:
                    heappush(frontier, (-inliers, source, target, rotation, direction))

        enqueue(root)
        while frontier:
            _, source, target, rotation, direction = heappop(frontier)
            if target in predictions:
                continue
            _, parent_rotation, parent_translation = predictions[source]
            predictions[target] = (
                scene, rotation @ parent_rotation, rotation @ parent_translation + direction,
            )
            enqueue(target)

    return pd.DataFrame.from_dict(
        predictions, orient="index", columns=["scene", "R", "t"],
    ).rename_axis("image").reset_index()


def predict_submission(template, image_root):
    """Predict scenes and poses in the order and format of a Kaggle template."""
    predicted = [
        predict_dataset(group["image"], image_root / dataset).assign(dataset=dataset)
        for dataset, group in template.groupby("dataset")
    ]
    keys = ["dataset", "image"]
    result = template.drop(
        columns=["scene", "rotation_matrix", "translation_vector"],
    ).merge(pd.concat(predicted), on=keys, how="left", validate="one_to_one")
    result["rotation_matrix"] = result["R"].map(_format_pose)
    result["translation_vector"] = result["t"].map(_format_pose)
    return result.loc[:, template.columns]


def _format_pose(array):
    return ";".join(f"{value:.12g}" for value in array.ravel())


def predict_dataset_sfm(image_names, image_dir, work_dir,
                        max_image_size=1024, max_num_features=4096, min_model_size=3):
    """Assignment 2, step 1: SIFT + exhaustive matching + incremental SfM with bundle adjustment.

    Each reconstruction COLMAP builds is one predicted scene (cluster).
    Images that are not registered in any reconstruction are predicted as outliers (cluster -1).
    Returns a DataFrame with columns image, cluster, R (3x3), t (3,).
    """
    import os
    import shutil
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import pycolmap

    work_dir = Path(work_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    link_dir = work_dir / "images"
    (work_dir / "sparse").mkdir(parents=True)
    link_dir.mkdir(parents=True)
    image_names = list(image_names)
    for name in image_names:  # only the given images are used (e.g. the held-out ones)
        os.symlink(Path(image_dir).resolve() / name, link_dir / name)
    db = work_dir / "database.db"

    # 1) SIFT features (the options API changed between pycolmap versions)
    try:
        if hasattr(pycolmap, "FeatureExtractionOptions"):
            opts = pycolmap.FeatureExtractionOptions()
            opts.max_image_size = max_image_size
            opts.sift.max_num_features = max_num_features
            pycolmap.extract_features(db, link_dir, extraction_options=opts)
        else:
            opts = pycolmap.SiftExtractionOptions()
            opts.max_image_size = max_image_size
            opts.max_num_features = max_num_features
            pycolmap.extract_features(db, link_dir, sift_options=opts)
    except (AttributeError, TypeError) as err:
        print("Using default extraction options:", err)
        db.unlink(missing_ok=True)
        pycolmap.extract_features(db, link_dir)

    # 2) Match every image pair and verify the matches geometrically
    pycolmap.match_exhaustive(db)

    # 3) Incremental SfM with bundle adjustment
    try:
        mapper_opts = pycolmap.IncrementalPipelineOptions()
        mapper_opts.min_model_size = min_model_size
        maps = pycolmap.incremental_mapping(db, link_dir, work_dir / "sparse", options=mapper_opts)
    except (AttributeError, TypeError) as err:
        print("Using default mapping options:", err)
        maps = pycolmap.incremental_mapping(db, link_dir, work_dir / "sparse")

    rows, seen = [], set()
    for cluster_id, rec in enumerate(maps.values()):
        for img in rec.images.values():
            registered = getattr(img, "has_pose", getattr(img, "registered", True))
            registered = registered() if callable(registered) else registered
            if not registered or img.name in seen:
                continue
            pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
            rows.append({"image": img.name, "cluster": cluster_id,
                         "R": np.array(pose.rotation.matrix()), "t": np.array(pose.translation)})
            seen.add(img.name)
    for name in image_names:
        if name not in seen:
            rows.append({"image": name, "cluster": -1,
                         "R": np.full((3, 3), np.nan), "t": np.full(3, np.nan)})
    return pd.DataFrame(rows)


# Assignment 2, step 2: DISK features + LightGlue matching, then the same COLMAP SfM as in step 1.
# torch, kornia and pycolmap are imported inside the functions, because Assignment 1 does not need them.

@lru_cache(maxsize=1)
def load_disk_lightglue():
    """Load the DISK and LightGlue networks once. Returns (device, disk, lightglue)."""
    import kornia.feature as KF
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    disk = KF.DISK.from_pretrained("depth").to(device).eval()
    lightglue = KF.LightGlueMatcher("disk").to(device).eval()
    return device, disk, lightglue


def disk_features(path, max_size=1024, num_features=4096):
    """Detect DISK keypoints and descriptors on a resized RGB image."""
    import kornia
    import torch

    device, disk, _ = load_disk_lightglue()
    with torch.inference_mode():
        img = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        scale = min(1.0, max_size / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        tensor = kornia.image_to_tensor(img, keepdim=False).float().to(device) / 255.0
        feats = disk(tensor, num_features, pad_if_not_divisible=True)[0]
        return {"kp": feats.keypoints, "desc": feats.descriptors,
                "hw": torch.tensor(tensor.shape[-2:], device=device), "scale": scale}


def lightglue_match(f1, f2):
    """Match two DISK feature sets with LightGlue. Returns an (N, 2) array of keypoint indices."""
    import kornia.feature as KF
    import torch

    device, _, lightglue = load_disk_lightglue()
    with torch.inference_mode():
        lafs1 = KF.laf_from_center_scale_ori(f1["kp"][None], torch.ones(1, len(f1["kp"]), 1, 1, device=device))
        lafs2 = KF.laf_from_center_scale_ori(f2["kp"][None], torch.ones(1, len(f2["kp"]), 1, 1, device=device))
        _, idxs = lightglue(f1["desc"], f2["desc"], lafs1, lafs2, hw1=f1["hw"], hw2=f2["hw"])
        return idxs.cpu().numpy()


def read_reconstructions(maps, image_names):
    """Every COLMAP model is one cluster; images that are not in any model become outliers (-1)."""
    rows, seen = [], set()
    for cluster_id, rec in enumerate(maps.values()):
        for img in rec.images.values():
            registered = getattr(img, "has_pose", getattr(img, "registered", True))
            registered = registered() if callable(registered) else registered
            if not registered or img.name in seen:
                continue
            pose = img.cam_from_world() if callable(img.cam_from_world) else img.cam_from_world
            rows.append({"image": img.name, "cluster": cluster_id,
                         "R": np.array(pose.rotation.matrix()), "t": np.array(pose.translation)})
            seen.add(img.name)
    for name in image_names:
        if name not in seen:
            rows.append({"image": name, "cluster": -1, "R": np.full((3, 3), np.nan), "t": np.full(3, np.nan)})
    return pd.DataFrame(rows)


def predict_dataset_lightglue(image_names, image_dir, work_dir, max_size=1024, num_features=4096,
                              min_matches=15, min_model_size=2, verbose=True):
    """DISK + LightGlue matches are written into a COLMAP database, then verified and reconstructed."""
    import pycolmap

    work_dir = Path(work_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    link_dir = work_dir / "images"
    link_dir.mkdir(parents=True)
    (work_dir / "sparse").mkdir()
    names = list(image_names)
    for name in names:
        os.symlink(Path(image_dir).resolve() / name, link_dir / name)
    db = work_dir / "database.db"
    # create an empty COLMAP database, then let COLMAP add the camera and image rows
    open_db = pycolmap.Database.open if hasattr(pycolmap.Database, "open") else pycolmap.Database
    open_db(str(db)).close()
    pycolmap.import_images(db, link_dir)

    con = sqlite3.connect(db)
    ids = dict(con.execute("SELECT name, image_id FROM images").fetchall())
    feats = {}
    for name in names:
        f = disk_features(link_dir / name, max_size, num_features)
        # back to original pixels; COLMAP puts the pixel center at +0.5
        kp = ((f["kp"].cpu().numpy() + 0.5) / f["scale"]).astype(np.float32)
        con.execute("INSERT OR REPLACE INTO keypoints VALUES (?, ?, ?, ?)", (ids[name], len(kp), 2, kp.tobytes()))
        feats[name] = f

    pair_lines, match_counts = [], []
    for a, b in itertools.combinations(names, 2):
        m = lightglue_match(feats[a], feats[b])
        match_counts.append(len(m))
        if len(m) < min_matches:
            continue
        i, j = ids[a], ids[b]
        if i > j:
            i, j, m = j, i, m[:, ::-1]
        m = np.ascontiguousarray(m, dtype=np.uint32)
        con.execute("INSERT OR REPLACE INTO matches VALUES (?, ?, ?, ?)",
                    (i * 2147483647 + j, len(m), 2, m.tobytes()))  # COLMAP's pair id (i < j)
        pair_lines.append(f"{a} {b}")
    con.commit()
    con.close()
    if verbose:
        print(f"pairs with >= {min_matches} matches: {len(pair_lines)} of {len(match_counts)}, "
              f"average matches per pair: {np.mean(match_counts) if match_counts else 0:.0f}")
    if not pair_lines:
        return read_reconstructions({}, names)

    (work_dir / "pairs.txt").write_text("\n".join(pair_lines))
    pycolmap.verify_matches(db, work_dir / "pairs.txt")
    mapper_opts = pycolmap.IncrementalPipelineOptions()
    mapper_opts.min_model_size = min_model_size
    maps = pycolmap.incremental_mapping(db, link_dir, work_dir / "sparse", options=mapper_opts)
    return read_reconstructions(maps, names)


def to_scorer_format(pred):
    """Convert our output (cluster numbers) to the format of score_validation (scene = clusterN / outliers)."""
    out = pred.copy()
    out["scene"] = out["cluster"].map(lambda c: "outliers" if c < 0 else f"cluster{c}")
    out["R"] = [R if c >= 0 else np.eye(3) for R, c in zip(out["R"], out["cluster"])]
    out["t"] = [t if c >= 0 else np.zeros(3) for t, c in zip(out["t"], out["cluster"])]
    return out[["image", "scene", "R", "t"]]


# Assignment 2, step 3: the step 2 pipeline in two parts, so we run the GPU matching once
# and can try many inlier thresholds after it.

def link_images(image_names, image_dir, link_dir):
    """Make a folder that contains only the given images."""
    link_dir.mkdir(parents=True)
    for name in image_names:
        os.symlink(Path(image_dir).resolve() / name, link_dir / name)


def build_match_db(image_names, image_dir, work_dir, max_size=1024, num_features=4096, min_matches=15):
    """Part 1 (GPU): DISK features, LightGlue matches and geometric verification, same settings as Step 2.
    Returns the path of the COLMAP database."""
    import pycolmap

    work_dir = Path(work_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    link_dir = work_dir / "images"
    names = list(image_names)
    link_images(names, image_dir, link_dir)
    db = work_dir / "database.db"
    open_db = pycolmap.Database.open if hasattr(pycolmap.Database, "open") else pycolmap.Database
    open_db(str(db)).close()
    pycolmap.import_images(db, link_dir)

    con = sqlite3.connect(db)
    ids = dict(con.execute("SELECT name, image_id FROM images").fetchall())
    feats = {}
    for name in names:
        f = disk_features(link_dir / name, max_size, num_features)
        # back to original pixels; COLMAP puts the pixel center at +0.5
        kp = ((f["kp"].cpu().numpy() + 0.5) / f["scale"]).astype(np.float32)
        con.execute("INSERT OR REPLACE INTO keypoints VALUES (?, ?, ?, ?)", (ids[name], len(kp), 2, kp.tobytes()))
        feats[name] = f

    pair_lines = []
    for a, b in itertools.combinations(names, 2):
        m = lightglue_match(feats[a], feats[b])
        if len(m) < min_matches:
            continue
        i, j = ids[a], ids[b]
        if i > j:
            i, j, m = j, i, m[:, ::-1]
        m = np.ascontiguousarray(m, dtype=np.uint32)
        con.execute("INSERT OR REPLACE INTO matches VALUES (?, ?, ?, ?)",
                    (i * 2147483647 + j, len(m), 2, m.tobytes()))  # COLMAP's pair id (i < j)
        pair_lines.append(f"{a} {b}")
    con.commit()
    con.close()

    if pair_lines:
        (work_dir / "pairs.txt").write_text("\n".join(pair_lines))
        pycolmap.verify_matches(db, work_dir / "pairs.txt")
    return db


def pair_inliers(db):
    """One row per verified image pair with its number of inliers (matches that passed the verification)."""
    con = sqlite3.connect(db)
    names = dict(con.execute("SELECT image_id, name FROM images").fetchall())
    rows = con.execute("SELECT pair_id, rows FROM two_view_geometries WHERE rows > 0").fetchall()
    con.close()
    return pd.DataFrame([(names[p // 2147483647], names[p % 2147483647], n) for p, n in rows],
                        columns=["image1", "image2", "inliers"])


def reconstruct_with_threshold(db, image_names, image_dir, work_dir, min_inliers, min_model_size=2):
    """Part 2 (CPU): copy the database, delete the pairs with fewer than min_inliers inliers, then run the SfM."""
    import pycolmap

    work_dir = Path(work_dir)
    shutil.rmtree(work_dir, ignore_errors=True)
    link_dir = work_dir / "images"
    names = list(image_names)
    link_images(names, image_dir, link_dir)
    (work_dir / "sparse").mkdir()
    db_copy = work_dir / "database.db"
    shutil.copy(db, db_copy)  # we never change the original database

    con = sqlite3.connect(db_copy)
    con.execute("DELETE FROM two_view_geometries WHERE rows < ?", (min_inliers,))
    con.commit()
    pairs_left = con.execute("SELECT COUNT(*) FROM two_view_geometries").fetchone()[0]
    con.close()
    if pairs_left == 0:
        return read_reconstructions({}, names)

    mapper_opts = pycolmap.IncrementalPipelineOptions()
    mapper_opts.min_model_size = min_model_size
    maps = pycolmap.incremental_mapping(db_copy, link_dir, work_dir / "sparse", options=mapper_opts)
    return read_reconstructions(maps, names)
