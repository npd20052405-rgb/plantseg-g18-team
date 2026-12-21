"""Strict image equality, alignment evidence and mask conflict characterization."""

import cv2
import numpy as np

D4 = ("identity", "rotate90", "rotate180", "rotate270", "flip_horizontal",
      "flip_horizontal_rotate90", "flip_vertical", "flip_horizontal_rotate270")


def variants(array):
    yield from ((name, np.rot90(array, turns)) for turns, name in enumerate(D4[:4]))
    flipped = np.fliplr(array)
    yield from ((name, np.rot90(flipped, turns)) for turns, name in enumerate(D4[4:]))


def exact_transform(left, right, possible=D4):
    for name, transformed in variants(right):
        if name in possible and np.array_equal(left, transformed):
            return name
    return ""


def coordinates(array):
    return np.ascontiguousarray(array)


def extract_features(image, sift):
    points, vectors = sift.detectAndCompute(image, None)
    return np.array([p.pt for p in points], dtype=np.float32).reshape(-1, 2), vectors


def correlation(a, b):
    left, right = a.astype(np.float32), b.astype(np.float32)
    left -= left.mean()
    right -= right.mean()
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(np.dot(left, right) / denominator) if denominator else 0.0


def align_evidence(left, right, f0, f1):
    """Estimate right-to-left affine alignment and score independently of the SIFT match."""
    p0, d0 = f0
    p1, d1 = f1
    if d0 is None or d1 is None or min(len(d0), len(d1)) < 2:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    def matches(a, b):
        return {pair[0].queryIdx: pair[0].trainIdx for pair in matcher.knnMatch(a, b, k=2)
                if len(pair) == 2 and pair[0].distance < .74 * pair[1].distance}

    forward, reverse = matches(d0, d1), matches(d1, d0)
    mutual = [(a, b) for a, b in forward.items() if reverse.get(b) == a]
    if len(mutual) < 8:
        return None
    p = p1[[b for _, b in mutual]].astype(np.float32, copy=False)
    q = p0[[a for a, _ in mutual]].astype(np.float32, copy=False)
    affine, keep = cv2.estimateAffine2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=2.5,
                                       maxIters=1500, confidence=.995, refineIters=5)
    if affine is None or keep is None:
        return None
    keep = keep.ravel().astype(bool)
    count = int(keep.sum())
    if count < 8:
        return None
    linear = affine[:, :2]
    scales = np.linalg.svd(linear, compute_uv=False)
    if scales[-1] < .18 or scales[0] > 5.5 or scales[0] / scales[-1] > 2.0 or np.linalg.det(linear) <= 0:
        return None
    h, w = left.shape
    warped = cv2.warpAffine(right, affine, (w, h))
    valid = cv2.warpAffine(np.ones(right.shape, dtype=np.uint8), affine, (w, h),
                           flags=cv2.INTER_NEAREST).astype(bool)
    # Discard interpolation boundaries before comparing intensities and gradients.
    valid = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    overlap = int(valid.sum())
    if overlap < 512:
        return None
    source_overlap = overlap / (right.size * abs(np.linalg.det(linear)))
    target_overlap = overlap / left.size
    overlap_smaller = min(1.0, max(source_overlap, target_overlap))
    hull_l = cv2.contourArea(cv2.convexHull(q[keep])) / left.size
    hull_r = cv2.contourArea(cv2.convexHull(p[keep])) / right.size
    residual = np.linalg.norm(p[keep] @ linear.T + affine[:, 2] - q[keep], axis=1)
    abs_diff = np.mean(np.abs(left[valid].astype(np.int16) - warped[valid].astype(np.int16)))
    intensity = correlation(left[valid], warped[valid])
    grad_l = cv2.Laplacian(left, cv2.CV_32F)
    grad_r = cv2.Laplacian(warped, cv2.CV_32F)
    gradient = correlation(grad_l[valid], grad_r[valid])
    tile_scores = []
    for ys in np.array_split(np.arange(h), 4):
        for xs in np.array_split(np.arange(w), 4):
            box = np.ix_(ys, xs)
            use = valid[box]
            if use.sum() >= 128 and left[box][use].std() >= 6:
                tile_scores.append(correlation(left[box][use], warped[box][use]))
    tile_low = float(np.quantile(tile_scores, .25)) if tile_scores else 0.0
    ratio = count / len(mutual)
    median_error = float(np.median(residual))
    strong = (count >= 20 and ratio >= .70 and min(hull_l, hull_r) >= .02
              and overlap_smaller >= .70 and median_error <= 1.25 and intensity >= .97
              and gradient >= .65 and len(tile_scores) >= 4 and tile_low >= .95)
    return {
        "inliers": count, "mutual_matches": len(mutual), "inlier_fraction": round(ratio, 6),
        "coverage_left": round(hull_l, 6), "coverage_right": round(hull_r, 6),
        "overlap_left": round(target_overlap, 6), "overlap_right": round(min(1, source_overlap), 6),
        "overlap_smaller_frame": round(overlap_smaller, 6),
        "median_reprojection_px": round(median_error, 6), "intensity_ncc": round(intensity, 6),
        "gradient_ncc": round(gradient, 6), "absolute_gray_error": round(float(abs_diff), 6),
        "textured_tiles": len(tile_scores), "tile_ncc_p25": round(tile_low, 6),
        "scale_min": round(float(scales[-1]), 6), "scale_max": round(float(scales[0]), 6),
        "rotation_degrees": round(float(np.degrees(np.arctan2(linear[1, 0], linear[0, 0]))), 3),
        "affine": affine.round(6).tolist(), "strong_alignment": strong,
    }


def mask_difference(left, right, iou):
    """Measure localization of disagreement; never edits or chooses a mask."""
    x, y = left > 0, right > 0
    diff = x ^ y
    count = int(diff.sum())
    kernel = np.ones((3, 3), np.uint8)
    # Count each side's excess near the opposite boundary in a square (Chebyshev) neighborhood.
    a, b = x.astype(np.uint8), y.astype(np.uint8)
    a_boundary = cv2.morphologyEx(a, cv2.MORPH_GRADIENT, kernel)
    b_boundary = cv2.morphologyEx(b, cv2.MORPH_GRADIENT, kernel)
    outer = x & ~y
    inner = y & ~x
    near1 = int(np.count_nonzero(outer & b_boundary) + np.count_nonzero(inner & a_boundary))
    wide = np.ones((5, 5), np.uint8)
    near3 = (np.count_nonzero(outer & cv2.dilate(b_boundary, wide))
             + np.count_nonzero(inner & cv2.dilate(a_boundary, wide)))
    boundary_fraction = near3 / count if count else 1.0
    area_l, area_r = int(a.sum()), int(b.sum())
    area_ratio = min(area_l, area_r) / max(area_l, area_r, 1)
    best, transform = iou, ""
    if iou < .95:
        for name, alternative in variants(y):
            if name == "identity" or alternative.shape != x.shape:
                continue
            common = np.count_nonzero(x & alternative)
            alternative_iou = common / max(area_l + area_r - common, 1)
            if alternative_iou > best:
                best, transform = alternative_iou, name

    if best >= .97 and best - iou >= .15 and transform:
        category = "alignment_hypothesis"
    elif iou >= .95 and count / diff.size <= .01 and boundary_fraction >= .98:
        category = "small_boundary_difference"
    elif iou < .50:
        category = "severe_disagreement"
    elif area_ratio < .80:
        category = "lesion_extent_difference"
    else:
        category = "mixed_disagreement"
    return {
        "category": category, "boundary_1px_fraction": near1 / count if count else 1,
        "boundary_3px_fraction": boundary_fraction, "disagreement_beyond_3px": int(count - near3),
        "area_ratio": area_ratio, "best_d4_iou": best, "best_d4_transform": transform,
    }
