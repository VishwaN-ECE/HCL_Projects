
import cv2
import numpy as np
import argparse
from pathlib import Path

# ============================================================
# DEPTH-GUIDED ADAPTIVE PANORAMA STITCHING
# Stable global affine + local homographies + depth risk
# ============================================================

RATIO_TEST = 0.85
RANSAC_THRESHOLD = 3.5
MIN_GLOBAL_INLIERS = 10
MIN_LOCAL_INLIERS = 8

GRID_X = 4
GRID_Y = 3

MIN_OVERLAP = 35
MAX_CANVAS_W = 1800
MAX_CANVAS_H = 1000

RISK_SIGMA_WEIGHT = 0.65
RISK_GRAD_WEIGHT = 0.35

LOCAL_RISK_START = 0.20
LOCAL_RISK_FULL = 0.75

LOCAL_BLEND_SIGMA = 35.0

SEAM_FEATHER = 6
# Remove thin source-image edge artifacts (frames/borders) from the
# stitching masks. This prevents white/black source borders becoming
# visible as an internal panorama seam.
EDGE_MASK_EROSION = 7

# ============================================================
# IO
# ============================================================

def load_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot read image: {path}")
    return img


def load_depth(path, target_shape):
    path = Path(path)

    if path.suffix.lower() == ".npy":
        d = np.load(str(path))
    elif path.suffix.lower() == ".npz":
        z = np.load(str(path))
        if len(z.files) == 0:
            raise RuntimeError(f"NPZ depth map is empty: {path}")
        d = z[z.files[0]]
    else:
        d = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if d is None:
        raise RuntimeError(f"Cannot read depth map: {path}")

    d = np.asarray(d)

    if d.ndim == 3:
        d = d[..., 0]

    if d.ndim != 2:
        raise RuntimeError(
            f"Depth map must be 2-D: {path}, shape={d.shape}"
        )

    d = d.astype(np.float32)

    # Invalid depth = NaN.
    d[~np.isfinite(d)] = np.nan

    if d.shape != target_shape:
        valid = np.isfinite(d)
        fill = np.nanmedian(d) if np.any(valid) else 0.0
        d = np.where(valid, d, fill).astype(np.float32)
        d = cv2.resize(
            d,
            (target_shape[1], target_shape[0]),
            interpolation=cv2.INTER_LINEAR
        )

    valid = np.isfinite(d)
    if not np.any(valid):
        raise RuntimeError(f"Depth map contains no valid values: {path}")

    fill = float(np.nanmedian(d))
    d = np.nan_to_num(d, nan=fill, posinf=fill, neginf=fill)

    return d


# ============================================================
# STITCHING MASK CLEANUP
# ============================================================

def erode_stitch_mask(mask, pixels=EDGE_MASK_EROSION):
    """
    Remove a thin perimeter from a source-image validity mask.

    This is deliberately applied to the geometric masks rather than
    modifying RGB pixels, so legitimate image content is preserved.
    It prevents camera/source-frame borders from becoming visible
    inside the panorama.
    """
    if pixels <= 0:
        return mask

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * pixels + 1, 2 * pixels + 1)
    )

    return cv2.erode(
        mask.astype(np.uint8),
        kernel,
        iterations=1
    ).astype(bool)


def feather_validity_mask(mask, radius=3):
    """
    Slightly soften only the validity boundary used for blending.
    The output remains boolean for geometry decisions.
    """
    if radius <= 0:
        return mask

    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1)
    )

    return cv2.erode(
        mask.astype(np.uint8),
        kernel,
        iterations=1
    ).astype(bool)


# ============================================================
# DEPTH RISK
# ============================================================

def normalize01(x):
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.percentile(x, 5))
    hi = float(np.percentile(x, 95))
    if hi - lo < 1e-8:
        return np.zeros_like(x, dtype=np.float32)
    return np.clip((x - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def depth_risk(depth):
    d = cv2.GaussianBlur(depth, (7, 7), 0)

    mean = cv2.GaussianBlur(d, (31, 31), 0)
    mean2 = cv2.GaussianBlur(d * d, (31, 31), 0)
    variance = np.maximum(mean2 - mean * mean, 0.0)
    sigma = np.sqrt(variance)

    gx = cv2.Sobel(d, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(d, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    r = (
        RISK_SIGMA_WEIGHT * normalize01(sigma)
        + RISK_GRAD_WEIGHT * normalize01(grad)
    )

    r = cv2.GaussianBlur(r, (15, 15), 0)
    return np.clip(r, 0.0, 1.0).astype(np.float32)


# ============================================================
# SIFT / MUTUAL MATCHING
# ============================================================

def sift_matches(img1, img2):
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create(
        nfeatures=10000,
        contrastThreshold=0.015,
        edgeThreshold=12,
        sigma=1.2
    )

    k1, d1 = sift.detectAndCompute(g1, None)
    k2, d2 = sift.detectAndCompute(g2, None)

    if d1 is None or d2 is None:
        raise RuntimeError("SIFT descriptors unavailable.")

    bf = cv2.BFMatcher(cv2.NORM_L2)

    f = bf.knnMatch(d1, d2, k=2)
    b = bf.knnMatch(d2, d1, k=2)

    fm = {}
    bm = {}

    for pair in f:
        if len(pair) == 2 and pair[0].distance < RATIO_TEST * pair[1].distance:
            fm[pair[0].queryIdx] = pair[0]

    for pair in b:
        if len(pair) == 2 and pair[0].distance < RATIO_TEST * pair[1].distance:
            bm[pair[0].queryIdx] = pair[0]

    mutual = []
    for qi, m in fm.items():
        rev = bm.get(m.trainIdx)
        if rev is not None and rev.trainIdx == qi:
            mutual.append(m)

    mutual.sort(key=lambda m: m.distance)

    return k1, k2, mutual


def spatial_filter(k1, matches, w, h):
    gx, gy = 12, 8
    max_cell = 8
    cells = {}

    for m in matches:
        if not (0 <= m.queryIdx < len(k1)):
            continue
        x, y = k1[m.queryIdx].pt
        cx = min(gx - 1, max(0, int(x / w * gx)))
        cy = min(gy - 1, max(0, int(y / h * gy)))
        cells.setdefault((cx, cy), []).append(m)

    out = []
    for values in cells.values():
        values.sort(key=lambda m: m.distance)
        out.extend(values[:max_cell])

    out.sort(key=lambda m: m.distance)
    return out


# ============================================================
# GLOBAL STABLE AFFINE
# ============================================================

def estimate_global_affine(k1, k2, matches):
    if len(matches) < MIN_GLOBAL_INLIERS:
        raise RuntimeError(
            f"Only {len(matches)} matches; "
            f"need at least {MIN_GLOBAL_INLIERS}."
        )

    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])

    # image2 -> image1
    A, mask = cv2.estimateAffinePartial2D(
        p2, p1,
        method=cv2.RANSAC,
        ransacReprojThreshold=RANSAC_THRESHOLD,
        maxIters=20000,
        confidence=0.999,
        refineIters=100
    )

    if A is None or mask is None:
        raise RuntimeError("Stable global affine estimation failed.")

    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())

    if count < MIN_GLOBAL_INLIERS:
        raise RuntimeError(f"Only {count} global affine inliers.")

    pred = cv2.transform(p2[None], A)[0]
    err = np.linalg.norm(pred - p1, axis=1)
    med_err = float(np.median(err[inliers]))

    # Sanity-check scale and rotation.
    a, b = float(A[0, 0]), float(A[0, 1])
    c, d = float(A[1, 0]), float(A[1, 1])

    scale_x = np.hypot(a, c)
    scale_y = np.hypot(b, d)
    rotation = np.degrees(np.arctan2(c, a))

    if not (0.75 <= scale_x <= 1.30 and 0.75 <= scale_y <= 1.30):
        raise RuntimeError(
            f"Global affine scale is unstable: "
            f"{scale_x:.3f}, {scale_y:.3f}"
        )

    if abs(rotation) > 15.0:
        raise RuntimeError(
            f"Global affine rotation is unstable: {rotation:.2f} deg. "
            "Check image overlap and feature matches."
        )

    # Finite corner sanity check before canvas creation.
    h_span = max(
        1.0,
        float(np.max(p2[:, 1]) - np.min(p2[:, 1]))
    )
    w_span = max(
        1.0,
        float(np.max(p2[:, 0]) - np.min(p2[:, 0]))
    )
    test_corners = np.float32([
        [0, 0],
        [w_span, 0],
        [w_span, h_span],
        [0, h_span]
    ])
    projected = cv2.transform(
        test_corners[None],
        A.astype(np.float32)
    )[0]

    if not np.all(np.isfinite(projected)):
        raise RuntimeError(
            "Global affine produced non-finite coordinates."
        )

    return A.astype(np.float64), inliers, med_err


# ============================================================
# HOMOGRAPHY UTILITIES
# ============================================================

def affine_to_homography(A):
    H = np.eye(3, dtype=np.float64)
    H[:2, :] = A
    return H


def apply_H(H, pts):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 1, 2)
    out = cv2.perspectiveTransform(pts, H)
    return out.reshape(-1, 2)


def homography_valid(H, w, h):
    if H is None or not np.all(np.isfinite(H)):
        return False

    corners = np.float32([
        [0, 0], [w - 1, 0],
        [w - 1, h - 1], [0, h - 1]
    ])

    try:
        p = apply_H(H, corners)
    except cv2.error:
        return False

    if not np.all(np.isfinite(p)):
        return False

    # Local models should not fling the image hundreds of pixels
    # beyond its expected neighborhood.
    span_w = np.ptp(p[:, 0])
    span_h = np.ptp(p[:, 1])

    if span_w < 0.45 * w or span_w > 2.5 * w:
        return False
    if span_h < 0.45 * h or span_h > 2.5 * h:
        return False

    return True


# ============================================================
# LOCAL HOMOGRAPHIES
# ============================================================

def estimate_local_models(k1, k2, matches, w, h):
    """Estimate local homography models, with a safe local-affine fallback."""
    models = {}
    cell_w = float(w) / GRID_X
    cell_h = float(h) / GRID_Y
    pad_x = 0.75 * cell_w
    pad_y = 0.75 * cell_h

    for cy in range(GRID_Y):
        for cx in range(GRID_X):
            cx0 = (cx + 0.5) * cell_w
            cy0 = (cy + 0.5) * cell_h

            x0 = max(0.0, cx0 - cell_w / 2.0 - pad_x)
            x1 = min(float(w), cx0 + cell_w / 2.0 + pad_x)
            y0 = max(0.0, cy0 - cell_h / 2.0 - pad_y)
            y1 = min(float(h), cy0 + cell_h / 2.0 + pad_y)

            selected = [
                m for m in matches
                if 0 <= m.queryIdx < len(k1)
                and 0 <= m.trainIdx < len(k2)
                and x0 <= k1[m.queryIdx].pt[0] < x1
                and y0 <= k1[m.queryIdx].pt[1] < y1
            ]

            if len(selected) < 5:
                continue

            p1 = np.float32([k1[m.queryIdx].pt for m in selected])
            p2 = np.float32([k2[m.trainIdx].pt for m in selected])

            best = None

            # Prefer a local homography.
            if len(selected) >= 6:
                H, mask = cv2.findHomography(
                    p2, p1, cv2.RANSAC, 4.0,
                    maxIters=15000, confidence=0.999
                )
                if H is not None and mask is not None:
                    inn = mask.ravel().astype(bool)
                    n = int(inn.sum())
                    if n >= 5:
                        pred = apply_H(H, p2)
                        e = np.linalg.norm(pred - p1, axis=1)
                        med = float(np.median(e[inn]))
                        try:
                            Hinv = np.linalg.inv(H)
                            cond = np.linalg.cond(H)
                        except np.linalg.LinAlgError:
                            Hinv = None
                            cond = np.inf

                        if Hinv is not None and np.isfinite(cond) and cond < 1e5 and med <= 6.0:
                            lc = np.float32([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
                            sc = apply_H(Hinv, lc)
                            sx = float(np.ptp(sc[:,0]))
                            sy = float(np.ptp(sc[:,1]))
                            if np.all(np.isfinite(sc)) and sx <= 4.0*(x1-x0) and sy <= 4.0*(y1-y0):
                                best = (H.astype(np.float64), n, med, "homography")

            # Local affine fallback when homography support is insufficient.
            if best is None and len(selected) >= 4:
                A, mask = cv2.estimateAffinePartial2D(
                    p2, p1, method=cv2.RANSAC,
                    ransacReprojThreshold=4.0,
                    maxIters=10000, confidence=0.999, refineIters=50
                )
                if A is not None and mask is not None:
                    inn = mask.ravel().astype(bool)
                    n = int(inn.sum())
                    if n >= 5:
                        pred = cv2.transform(p2[None], A.astype(np.float32))[0]
                        e = np.linalg.norm(pred - p1, axis=1)
                        med = float(np.median(e[inn]))
                        if np.isfinite(med) and med <= 5.0:
                            best = (
                                affine_to_homography(A),
                                n,
                                med,
                                "local_affine"
                            )

            if best is not None:
                H, support, error, model_type = best
                models[(cx, cy)] = {
                    "H": H,
                    "support": support,
                    "error": float(error),
                    "type": model_type
                }

    return models


# ============================================================
# CANVAS FROM GLOBAL AFFINE
# ============================================================

def create_canvas(image1, image2, A):
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]

    corners2 = np.float32([
        [0, 0], [w2 - 1, 0],
        [w2 - 1, h2 - 1], [0, h2 - 1]
    ])

    projected = cv2.transform(
        corners2[None],
        A.astype(np.float32)
    )[0]

    min_x = min(0.0, float(projected[:, 0].min()))
    max_x = max(float(w1 - 1), float(projected[:, 0].max()))

    min_y = min(0.0, float(projected[:, 1].min()))
    max_y = max(float(h1 - 1), float(projected[:, 1].max()))

    canvas_w = int(np.ceil(max_x - min_x + 1))
    canvas_h = int(np.ceil(max_y - min_y + 1))

    if canvas_w > MAX_CANVAS_W or canvas_h > MAX_CANVAS_H:
        raise RuntimeError(
            f"Stable affine canvas is too large: "
            f"{canvas_w} x {canvas_h}"
        )

    offset = np.array([-min_x, -min_y], dtype=np.float64)

    T = np.array([
        [1, 0, offset[0]],
        [0, 1, offset[1]],
        [0, 0, 1]
    ], dtype=np.float64)

    H_global_canvas = T @ affine_to_homography(A)

    return canvas_w, canvas_h, offset, H_global_canvas


# ============================================================
# FORWARD MASKS
# ============================================================

def make_masks(image1, image2, H_global_canvas, canvas_size):
    cw, ch = canvas_size
    h1, w1 = image1.shape[:2]
    h2, w2 = image2.shape[:2]

    mask1 = np.ones((h1, w1), np.uint8) * 255

    mask2 = np.ones((h2, w2), np.uint8) * 255

    warped1 = cv2.warpPerspective(
        mask1,
        np.eye(3),
        (cw, ch),
        flags=cv2.INTER_NEAREST
    )

    warped2 = cv2.warpPerspective(
        mask2,
        H_global_canvas,
        (cw, ch),
        flags=cv2.INTER_NEAREST
    )

    return warped1 > 0, warped2 > 0


# ============================================================
# ADAPTIVE INVERSE WARP
# ============================================================

def adaptive_warp(
    image2, depth_risk1, depth_risk2, A,
    local_models, offset, canvas_size
):
    """Depth-controlled interpolation of global and local coordinates."""
    cw, ch = canvas_size
    h1, w1 = depth_risk1.shape

    yy, xx = np.indices((ch, cw), dtype=np.float32)
    q = np.stack([
        xx.ravel() - float(offset[0]),
        yy.ravel() - float(offset[1])
    ], axis=1)

    Ainv = np.linalg.inv(affine_to_homography(A))
    p_global = apply_H(Ainv, q)

    xi = np.rint(q[:,0]).astype(np.int32)
    yi = np.rint(q[:,1]).astype(np.int32)
    valid_ref = (
        (xi >= 0) & (xi < w1) &
        (yi >= 0) & (yi < h1)
    )

    risk = np.zeros(len(q), np.float32)
    risk[valid_ref] = depth_risk1[yi[valid_ref], xi[valid_ref]]

    local_sum = np.zeros_like(p_global, dtype=np.float64)
    local_weight = np.zeros(len(q), np.float32)

    for (cx, cy), model in local_models.items():
        x0 = cx * w1 / GRID_X
        x1 = (cx + 1) * w1 / GRID_X
        y0 = cy * h1 / GRID_Y
        y1 = (cy + 1) * h1 / GRID_Y

        ex = 0.25 * (x1 - x0)
        ey = 0.25 * (y1 - y0)

        ids = np.where(
            (q[:,0] >= x0-ex) & (q[:,0] < x1+ex) &
            (q[:,1] >= y0-ey) & (q[:,1] < y1+ey) &
            valid_ref
        )[0]

        if len(ids) == 0:
            continue

        try:
            Hinv = np.linalg.inv(model["H"])
        except np.linalg.LinAlgError:
            continue

        pl = apply_H(Hinv, q[ids])

        good = (
            np.isfinite(pl[:,0]) & np.isfinite(pl[:,1]) &
            (pl[:,0] >= 0) & (pl[:,0] < image2.shape[1]-1) &
            (pl[:,1] >= 0) & (pl[:,1] < image2.shape[0]-1)
        )

        if not np.any(good):
            continue

        support_factor = np.clip(model["support"] / 15.0, 0.35, 1.0)
        error_factor = float(np.exp(-model["error"] / 3.0))
        confidence = float(np.clip(support_factor * error_factor, 0.20, 1.0))

        center_x = (cx + 0.5) * w1 / GRID_X
        center_y = (cy + 0.5) * h1 / GRID_Y
        sx = max(1.0, 0.65*(x1-x0))
        sy = max(1.0, 0.65*(y1-y0))

        spatial = np.exp(
            -0.5 * (
                ((q[ids,0]-center_x)/sx)**2 +
                ((q[ids,1]-center_y)/sy)**2
            )
        ).astype(np.float32)

        weights = confidence * spatial * good.astype(np.float32)
        local_sum[ids] += pl * weights[:,None]
        local_weight[ids] += weights

    supported = local_weight > 1e-6
    p_local = p_global.copy()
    p_local[supported] = (
        local_sum[supported] /
        local_weight[supported,None]
    )

    strength = np.clip(
        (risk - LOCAL_RISK_START) /
        max(1e-6, LOCAL_RISK_FULL - LOCAL_RISK_START),
        0.0, 1.0
    )

    alpha = np.clip(
        strength * np.clip(local_weight, 0.0, 1.0) * 0.85,
        0.0, 0.85
    )
    alpha[~supported] = 0.0

    p_final = (
        (1.0-alpha[:,None])*p_global +
        alpha[:,None]*p_local
    )

    map_x = p_final[:,0].reshape(ch,cw).astype(np.float32)
    map_y = p_final[:,1].reshape(ch,cw).astype(np.float32)

    warped = cv2.remap(
        image2, map_x, map_y, cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0,0,0)
    )

    valid2 = (
        (p_final[:,0] >= 0) &
        (p_final[:,0] < image2.shape[1]-1) &
        (p_final[:,1] >= 0) &
        (p_final[:,1] < image2.shape[0]-1)
    ).reshape(ch,cw)

    sx = np.rint(p_global[:,0]).astype(np.int32)
    sy = np.rint(p_global[:,1]).astype(np.int32)
    valid_d2 = (
        (sx >= 0) & (sx < depth_risk2.shape[1]) &
        (sy >= 0) & (sy < depth_risk2.shape[0])
    )

    risk2 = np.zeros(len(q), np.float32)
    risk2[valid_d2] = depth_risk2[sy[valid_d2], sx[valid_d2]]

    return warped, valid2, risk, risk2, alpha.reshape(ch,cw)


# ============================================================
# EXPOSURE CORRECTION
# ============================================================

def exposure_correct(base, warped, overlap):
    ys, xs = np.where(overlap)

    if len(xs) < 300:
        return warped

    # Exclude extreme borders.
    h = base.shape[0]
    keep = (
        (ys > 0.10 * h) &
        (ys < 0.90 * h)
    )

    ys = ys[keep]
    xs = xs[keep]

    if len(xs) < 200:
        return warped

    a = base[ys, xs].astype(np.float32)
    b = warped[ys, xs].astype(np.float32)

    # Robust per-channel gain + bias estimated from the overlap.
    # Percentile clipping prevents a bright lamp or dark bookshelf
    # from dominating the photometric correction.
    med_a = np.median(a, axis=0)
    med_b = np.median(b, axis=0)

    gain = med_a / np.maximum(
        med_b,
        1.0
    )

    gain = np.clip(
        gain,
        0.80,
        1.25
    )

    bias = med_a - gain * med_b
    bias = np.clip(
        bias,
        -25.0,
        25.0
    )

    w32 = warped.astype(np.float32)

    corrected = (
        w32 * gain[None, None, :] +
        bias[None, None, :]
    )

    return np.clip(
        corrected,
        0,
        255
    ).astype(np.uint8)


# ============================================================
# RISK-AWARE SEAM
# ============================================================

def blend_panorama(
    image1,
    image2,
    mask1,
    mask2,
    risk
):
    """
    Seam-aware panorama composition.

    The seam is selected using:
      - photometric difference,
      - gradient disagreement,
      - depth risk,
      - distance from overlap boundaries.

    A narrow cosine transition is then applied around the seam.
    Source-edge pixels are excluded by the cleaned masks.
    """
    h, w = mask1.shape
    overlap = mask1 & mask2

    result = np.zeros_like(image1)

    only1 = mask1 & ~mask2
    only2 = mask2 & ~mask1

    result[only1] = image1[only1]
    result[only2] = image2[only2]

    if not np.any(overlap):
        result[mask1] = image1[mask1]
        result[mask2] = image2[mask2]
        return result, None

    g1 = cv2.cvtColor(
        image1, cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    g2 = cv2.cvtColor(
        image2, cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    # Low-frequency photometric mismatch.
    b1 = cv2.GaussianBlur(g1, (9, 9), 0)
    b2 = cv2.GaussianBlur(g2, (9, 9), 0)

    intensity = np.abs(b1 - b2)

    # High-frequency structural mismatch.
    gx1 = cv2.Sobel(g1, cv2.CV_32F, 1, 0, 3)
    gy1 = cv2.Sobel(g1, cv2.CV_32F, 0, 1, 3)
    gx2 = cv2.Sobel(g2, cv2.CV_32F, 1, 0, 3)
    gy2 = cv2.Sobel(g2, cv2.CV_32F, 0, 1, 3)

    gradient = (
        np.abs(gx1 - gx2) +
        np.abs(gy1 - gy2)
    )

    risk_map = np.asarray(
        risk, dtype=np.float32
    )

    if risk_map.ndim == 1:
        risk_map = risk_map.reshape(h, w)
    elif risk_map.shape != (h, w):
        risk_map = cv2.resize(
            risk_map,
            (w, h),
            interpolation=cv2.INTER_LINEAR
        )

    # Distance to overlap boundary. Seams close to the overlap edge
    # are discouraged because they are more sensitive to residual
    # registration error.
    dist = cv2.distanceTransform(
        overlap.astype(np.uint8),
        cv2.DIST_L2,
        5
    )

    dist_penalty = 1.0 / (dist + 3.0)

    cost = (
        0.48 * intensity +
        0.30 * gradient +
        0.14 * risk_map * 255.0 +
        20.0 * dist_penalty
    )

    # --------------------------------------------------------
    # Dynamic-programming seam.
    # Each row chooses a seam position while penalizing large
    # horizontal jumps between neighboring rows.
    # --------------------------------------------------------
    seam = np.full(h, -1, dtype=np.int32)

    for y in range(h):
        xs = np.where(overlap[y])[0]

        if len(xs) < 8:
            continue

        left = int(xs.min())
        right = int(xs.max())

        width = right - left + 1

        margin = max(
            5,
            int(0.15 * width)
        )

        lo = left + margin
        hi = right - margin

        if hi <= lo:
            lo, hi = left, right

        values = cost[y, lo:hi + 1]

        if values.size == 0:
            continue

        if y == 0 or seam[y - 1] < 0:
            seam[y] = lo + int(np.argmin(values))
            continue

        prev = int(seam[y - 1])

        # Search in a limited neighborhood. This produces a smooth
        # seam rather than independent row-by-row zig-zagging.
        radius = max(
            12,
            int(0.12 * width)
        )

        p0 = max(lo, prev - radius)
        p1 = min(hi, prev + radius)

        # The overlap interval can move abruptly from one row to
        # another for rotated/projectively shifted images. In that
        # case [p0, p1] can be empty. Never call argmin() on an
        # empty candidate set.
        if p1 < p0:
            values = cost[y, lo:hi + 1]
            seam[y] = lo + int(np.argmin(values))
            continue

        candidate = cost[y, p0:p1 + 1]

        if candidate.size == 0:
            values = cost[y, lo:hi + 1]
            if values.size == 0:
                seam[y] = prev
            else:
                seam[y] = lo + int(np.argmin(values))
            continue

        jump = np.abs(
            np.arange(p0, p1 + 1) - prev
        ).astype(np.float32)

        total = candidate + 0.75 * jump

        if total.size == 0:
            values = cost[y, lo:hi + 1]
            seam[y] = (
                prev
                if values.size == 0
                else lo + int(np.argmin(values))
            )
        else:
            seam[y] = p0 + int(np.argmin(total))

    valid_rows = np.where(seam >= 0)[0]

    if len(valid_rows) == 0:
        return result, None

    # Fill rows without overlap by interpolation.
    if len(valid_rows) < h:
        seam_f = np.interp(
            np.arange(h),
            valid_rows,
            seam[valid_rows]
        )
        seam = np.rint(seam_f).astype(np.int32)

    # Smooth only mildly; do not destroy local seam placement.
    seam = np.rint(
        cv2.GaussianBlur(
            seam.astype(np.float32).reshape(-1, 1),
            (1, 11),
            0
        ).ravel()
    ).astype(np.int32)

    # --------------------------------------------------------
    # Compose with a cosine feather around the seam.
    # --------------------------------------------------------
    feather = max(4, SEAM_FEATHER)

    for y in range(h):
        s = int(
            np.clip(
                seam[y],
                0,
                w - 1
            )
        )

        x0 = max(0, s - feather)
        x1 = min(w - 1, s + feather)

        # Left side = image 2.
        ids = np.where(
            overlap[y, :x0]
        )[0]

        if len(ids):
            result[y, ids] = image2[y, ids]

        # Right side = image 1.
        ids = np.where(
            overlap[y, x1 + 1:]
        )[0]

        if len(ids):
            ids = ids + x1 + 1
            result[y, ids] = image1[y, ids]

        # Smooth transition.
        if x1 >= x0:
            xs = np.arange(
                x0,
                x1 + 1
            )

            valid = overlap[y, xs]

            if np.any(valid):
                xv = xs[valid]

                t = (
                    xv.astype(np.float32) - x0
                ) / max(
                    1.0,
                    float(x1 - x0)
                )

                # Smoothstep/cosine transition.
                a = (
                    0.5 -
                    0.5 * np.cos(
                        np.pi * t
                    )
                )

                p1 = image1[
                    y, xv
                ].astype(np.float32)

                p2 = image2[
                    y, xv
                ].astype(np.float32)

                mixed = (
                    (1.0 - a[:, None]) * p2 +
                    a[:, None] * p1
                )

                result[
                    y, xv
                ] = np.clip(
                    mixed,
                    0,
                    255
                ).astype(np.uint8)

    return result, seam


# ============================================================
# DEBUG OUTPUT
# ============================================================

def save_risk(risk, path):
    out = np.clip(risk * 255, 0, 255).astype(np.uint8)
    out = cv2.applyColorMap(out, cv2.COLORMAP_JET)
    cv2.imwrite(str(path), out)


def save_matches(
    img1, img2, k1, k2, matches, inliers, path
):
    good = [
        m for m, ok in zip(matches, inliers)
        if ok
    ]

    good = good[:100]

    if not good:
        return

    out = cv2.drawMatches(
        img1, k1,
        img2, k2,
        good,
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )

    cv2.imwrite(
        str(path),
        out,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )



# ============================================================
# FINAL CONTENT CROP
# ============================================================

def crop_to_valid_panorama(panorama, mask1, mask2):
    """Crop to the largest axis-aligned rectangle inside valid geometry."""
    valid = (mask1 | mask2).astype(np.uint8)
    h, w = valid.shape

    if not np.any(valid):
        return panorama, mask1, mask2, (0,0,w,h)

    heights = np.zeros(w, dtype=np.int32)
    best_area = 0
    best = (0,0,w,h)

    for y in range(h):
        heights[valid[y] > 0] += 1
        heights[valid[y] == 0] = 0
        stack = []

        for x in range(w+1):
            cur = heights[x] if x < w else 0

            while stack and cur < heights[stack[-1]]:
                hv = heights[stack.pop()]
                left = stack[-1]+1 if stack else 0
                width = x-left
                area = hv*width

                if area > best_area:
                    best_area = area
                    best = (
                        left,
                        y-hv+1,
                        width,
                        hv
                    )
            stack.append(x)

    x0,y0,rw,rh = best

    # Prevent pathological crop if overlap masks are fragmented.
    if rw < 0.45*w or rh < 0.45*h:
        ys,xs = np.where(valid > 0)
        x0,x1 = int(xs.min()),int(xs.max())
        y0,y1 = int(ys.min()),int(ys.max())
        rw,rh = x1-x0+1,y1-y0+1

    return (
        panorama[y0:y0+rh,x0:x0+rw],
        mask1[y0:y0+rh,x0:x0+rw],
        mask2[y0:y0+rh,x0:x0+rw],
        (x0,y0,rw,rh)
    )


# ============================================================
# FINAL DISTANCE BLEND
# ============================================================

def final_distance_blend(image1, image2, mask1, mask2, result):
    """Apply only a narrow feather inside the overlap."""
    overlap = mask1 & mask2

    if not np.any(overlap):
        return result

    d1 = cv2.distanceTransform(
        mask1.astype(np.uint8), cv2.DIST_L2, 5
    )
    d2 = cv2.distanceTransform(
        mask2.astype(np.uint8), cv2.DIST_L2, 5
    )

    alpha = d2 / (d1 + d2 + 1e-6)

    out = result.copy()

    for y in range(out.shape[0]):
        ids = np.where(overlap[y])[0]
        if len(ids) < 8:
            continue

        lo, hi = int(ids.min()), int(ids.max())
        width = hi - lo

        if width < 8:
            continue

        center = 0.5 * (lo + hi)
        half_band = max(8.0, 0.12 * width)

        x0 = max(lo, int(center - half_band))
        x1 = min(hi, int(center + half_band))

        x = np.arange(x0, x1 + 1)
        valid = overlap[y, x]

        if not np.any(valid):
            continue

        xx = x[valid]
        a = alpha[y, xx][:, None]

        p1 = image1[y, xx].astype(np.float32)
        p2 = image2[y, xx].astype(np.float32)

        mixed = (1.0 - a) * p1 + a * p2
        out[y, xx] = np.clip(mixed, 0, 255).astype(np.uint8)

    return out


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("image1")
    parser.add_argument("image2")
    parser.add_argument("depth1")
    parser.add_argument("depth2")

    parser.add_argument(
        "--output",
        default="depth_guided_adaptive_panorama.png"
    )

    parser.add_argument(
        "--no-display",
        action="store_true"
    )

    args = parser.parse_args()

    img1 = load_rgb(args.image1)
    img2 = load_rgb(args.image2)

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    d1 = load_depth(
        args.depth1,
        (h1, w1)
    )

    d2 = load_depth(
        args.depth2,
        (h2, w2)
    )

    print("=" * 78)
    print("DEPTH-GUIDED ADAPTIVE PANORAMA - SEAMLESS FINAL")
    print("STABLE GLOBAL AFFINE + LOCAL HOMOGRAPHY + DEPTH RISK")
    print("=" * 78)

    print(
        f"Image 1 : {args.image1} ({w1} x {h1})"
    )
    print(
        f"Image 2 : {args.image2} ({w2} x {h2})"
    )

    # --------------------------------------------------------
    # DEPTH RISK
    # --------------------------------------------------------

    r1 = depth_risk(d1)
    r2 = depth_risk(d2)

    print()
    print("DEPTH RISK")
    print(f"  Image 1 mean risk     : {r1.mean():.4f}")
    print(f"  Image 2 mean risk     : {r2.mean():.4f}")

    # --------------------------------------------------------
    # MATCHING
    # --------------------------------------------------------

    k1, k2, mutual = sift_matches(img1, img2)

    spatial = spatial_filter(
        k1,
        mutual,
        w1,
        h1
    )

    print()
    print("FEATURE MATCHING")
    print(f"  Keypoints image 1     : {len(k1)}")
    print(f"  Keypoints image 2     : {len(k2)}")
    print(f"  Mutual matches        : {len(mutual)}")
    print(f"  Spatial matches       : {len(spatial)}")

    # --------------------------------------------------------
    # GLOBAL STABLE AFFINE
    # --------------------------------------------------------

    A, inliers, global_error = estimate_global_affine(
        k1, k2, spatial
    )

    print()
    print("STABLE GLOBAL AFFINE")
    print(f"  Inliers               : {int(inliers.sum())}")
    print(f"  Median reprojection   : {global_error:.3f}px")
    print("  Rotation/scale/shear : constrained")
    print("  Projective distortion: DISABLED")

    print("  A_GLOBAL:")
    print(A)

    # --------------------------------------------------------
    # LOCAL MODELS
    # --------------------------------------------------------

    local_models = estimate_local_models(
        k1, k2, spatial, w1, h1
    )

    print()
    print("LOCAL HOMOGRAPHIES")
    print(
        f"  Valid local models    : "
        f"{len(local_models)} / {GRID_X * GRID_Y}"
    )

    for key in sorted(local_models):
        m = local_models[key]
        print(
            f"  Cell {key}: "
            f"type={m.get('type', 'homography')}, "
            f"support={m['support']}, "
            f"error={m['error']:.2f}px"
        )

    # --------------------------------------------------------
    # CANVAS
    # --------------------------------------------------------

    cw, ch, offset, Hglobal = create_canvas(
        img1, img2, A
    )

    print()
    print("STABLE GLOBAL CANVAS")
    print(f"  Canvas size           : {cw} x {ch}")

    # --------------------------------------------------------
    # ADAPTIVE WARP
    # --------------------------------------------------------

    warped2, mask2, risk1_out, risk2_out, alpha = adaptive_warp(
        img2,
        r1,
        r2,
        A,
        local_models,
        offset,
        (cw, ch)
    )

    # Image 1 canvas.
    canvas1 = np.zeros(
        (ch, cw, 3),
        dtype=np.uint8
    )

    ox = int(round(offset[0]))
    oy = int(round(offset[1]))

    canvas1[
        oy:oy + h1,
        ox:ox + w1
    ] = img1

    mask1 = np.zeros(
        (ch, cw),
        dtype=bool
    )

    mask1[
        oy:oy + h1,
        ox:ox + w1
    ] = True

    # Remove thin source-image perimeter artifacts from both masks.
    # This is what prevents white/black frame lines from appearing
    # inside the final panorama.
    mask1 = erode_stitch_mask(mask1)
    mask2 = erode_stitch_mask(mask2)

    overlap = mask1 & mask2

    overlap_ratio = float(overlap.sum()) / max(
        1,
        min(int(mask1.sum()), int(mask2.sum()))
    )

    if overlap_ratio < 0.03:
        raise RuntimeError(
            "Insufficient overlap between the two images: "
            f"{overlap_ratio:.3f}"
        )

    print()
    print("ADAPTIVE WARP")
    print(
        f"  Overlap pixels        : "
        f"{int(overlap.sum())}"
    )
    mean_local_influence = (
        float(alpha[mask2].mean())
        if np.any(mask2)
        else 0.0
    )

    print(
        f"  Mean local influence  : "
        f"{mean_local_influence:.4f}"
    )

    # Save this scalar before crop_to_valid_panorama() changes
    # mask2 from the full canvas size to the cropped size.
    adaptive_influence_mean = mean_local_influence

    if len(local_models) == 0:
        print(
            "  Local fallback        : "
            "GLOBAL AFFINE ONLY"
        )
    else:
        print(
            "  Local fallback        : "
            "GLOBAL AFFINE where local support/risk is insufficient"
        )

    # --------------------------------------------------------
    # RISK MAP DIAGNOSTIC
    # --------------------------------------------------------
    risk_canvas = np.asarray(risk1_out, dtype=np.float32)

    if risk_canvas.ndim == 1:
        risk_canvas = risk_canvas.reshape(ch, cw)

    risk_visual = np.clip(
        risk_canvas * 255.0,
        0,
        255
    ).astype(np.uint8)

    cv2.imwrite(
        str(Path(args.output).with_name("depth_risk_canvas.png")),
        risk_visual
    )

    # --------------------------------------------------------
    # EXPOSURE
    # --------------------------------------------------------

    warped2 = exposure_correct(
        canvas1,
        warped2,
        overlap
    )

    # --------------------------------------------------------
    # SEAM + BLENDING
    # --------------------------------------------------------

    panorama, seam = blend_panorama(
        canvas1,
        warped2,
        mask1,
        mask2,
        risk1_out
    )

    # Crop empty geometric canvas using validity masks.
    panorama, mask1, mask2, crop_box = crop_to_valid_panorama(
        panorama,
        mask1,
        mask2
    )

    # Small final feathering to suppress photometric discontinuities.
    x0, y0, cw_crop, ch_crop = crop_box

    panorama = final_distance_blend(
        canvas1[y0:y0 + ch_crop, x0:x0 + cw_crop],
        warped2[y0:y0 + ch_crop, x0:x0 + cw_crop],
        mask1,
        mask2,
        panorama
    )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    out = Path(args.output)

    # Main panorama.
    cv2.imwrite(
        str(out),
        panorama,
        [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )

    # Also save a transparency-aware version so geometric canvas
    # triangles are not confused with scene content.
    alpha_channel = (
        ((mask1 | mask2).astype(np.uint8) * 255)
    )
    rgba = cv2.cvtColor(panorama, cv2.COLOR_BGR2BGRA)
    rgba[:, :, 3] = alpha_channel
    cv2.imwrite(
        str(out.with_name(out.stem + "_alpha.png")),
        rgba,
        [cv2.IMWRITE_PNG_COMPRESSION, 1]
    )

    jpg = out.with_suffix(".jpg")

    cv2.imwrite(
        str(jpg),
        panorama,
        [cv2.IMWRITE_JPEG_QUALITY, 100]
    )

    save_risk(
        r1,
        out.with_name("depth_risk_image1.jpg")
    )

    save_risk(
        r2,
        out.with_name("depth_risk_image2.jpg")
    )

    save_matches(
        img1,
        img2,
        k1,
        k2,
        spatial,
        inliers,
        out.with_name("depth_adaptive_inlier_matches.jpg")
    )

    summary = out.with_name(
        "depth_adaptive_summary.txt"
    )

    summary.write_text(
        "\n".join([
            "DEPTH-GUIDED ADAPTIVE PANORAMA",
            "================================",
            f"Image 1: {args.image1}",
            f"Image 2: {args.image2}",
            f"Image 1 size: {w1} x {h1}",
            f"Image 2 size: {w2} x {h2}",
            f"Mutual matches: {len(mutual)}",
            f"Spatial matches: {len(spatial)}",
            f"Global affine inliers: {int(inliers.sum())}",
            f"Global median error: {global_error:.4f}",
            f"Local models: {len(local_models)} / {GRID_X * GRID_Y}",
            f"Canvas: {cw} x {ch}",
            f"Final panorama: {panorama.shape[1]} x {panorama.shape[0]}",
            f"Overlap pixels: {int(overlap.sum())}",
            f"Mean adaptive local influence: "
            f"{adaptive_influence_mean:.6f}",
            "Global geometry: stable affine",
            "Local geometry: homography",
            "Depth risk: enabled",
            "Adaptive coordinate interpolation: enabled",
            "Image 1: reference",
        ]),
        encoding="utf-8"
    )

    print()
    print(
        f"  Local geometry status  : "
        f"{len(local_models)} valid model(s)"
    )
    print("=" * 78)
    print("FINAL RESULT")
    print("=" * 78)
    print(
        f"  Panorama              : {out}"
    )
    print(
        f"  JPG                   : {jpg}"
    )
    print(
        f"  Risk maps             : "
        f"depth_risk_image1.jpg / depth_risk_image2.jpg"
    )
    print(
        f"  Match diagnostic      : "
        f"depth_adaptive_inlier_matches.jpg"
    )
    print(
        f"  Summary               : {summary}"
    )
    print()
    print("Completed successfully.")

    if not args.no_display:
        display = panorama.copy()

        scale = min(
            1.0,
            1450.0 / max(1, display.shape[1]),
            820.0 / max(1, display.shape[0])
        )

        if scale < 1:
            display = cv2.resize(
                display,
                None,
                fx=scale,
                fy=scale,
                interpolation=cv2.INTER_AREA
            )

        cv2.imshow(
            "Depth-Guided Adaptive Panorama",
            display
        )
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
