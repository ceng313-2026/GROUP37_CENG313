"""A feature-matching baseline for relative camera pose."""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import combinations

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
