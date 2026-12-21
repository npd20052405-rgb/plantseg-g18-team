"""G7.3-B image-level sufficient statistics and fixed spatial controls."""
import cv2
import numpy as np


REGIONS = ("pred_0_2", "pred_3_5", "pred_6_10", "pred_gt10", "gt_0_2", "gt_gt2")
CELLS = ("TP", "TN", "FP", "FN")


def boundary(mask, radius):
    mask = mask.astype(np.uint8)
    kernel = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    return cv2.dilate(mask, kernel) != cv2.erode(mask, kernel)


def divide(total, count):
    return np.divide(total, count, out=np.zeros_like(total, dtype=float), where=count > 0)


def buckets(index, count, *fields):
    return np.column_stack([np.bincount(index, minlength=count)] +
                           [np.bincount(index, weights=x, minlength=count) for x in fields])


def residual_variance(sums):
    count, p, y = sums[..., :3].transpose(2, 0, 1)
    error = p - y
    residual = divide(error, count)
    pooled = divide(error.sum(0), count.sum(0))
    return np.sum(count * (residual - pooled) ** 2) / count.sum()


def summarize(probability, truth, bce):
    pred = probability >= 0.5
    near = boundary(pred, 2)
    gt_near = boundary(truth, 2)
    bands = np.select([near, boundary(pred, 5), boundary(pred, 10)], [0, 1, 2], default=3)
    cell = np.select([pred & truth, ~pred & ~truth, pred], [0, 1, 2], default=3).ravel()
    p, y, loss = probability.ravel(), truth.ravel(), bce.ravel()
    conf = np.where(pred.ravel(), p, 1 - p)
    high = conf >= 0.9
    fields = (loss, high, high * loss, conf, conf >= 0.99)
    region = np.concatenate((buckets(bands.ravel()*4 + cell, 16, *fields).reshape(4, 4, -1),
                             buckets((~gt_near).ravel()*4 + cell, 8, *fields).reshape(2, 4, -1)))
    bin20 = np.minimum((p * 20).astype(int), 19)
    shifted = np.roll(near, (near.shape[0]//2, near.shape[1]//2), axis=(0, 1))
    real = buckets((~near).ravel()*20 + bin20, 40, p, y, (p-y)**2).reshape(2, 20, 4)
    null = buckets((~shifted).ravel()*20 + bin20, 40, p, y).reshape(2, 20, 3)
    r = []
    for width in (2, 1):
        r.append([residual_variance(a.reshape(2, 20//width, width, -1).sum(2)) for a in (real, null)])

    # Fractional exact matching within image. Each stratum receives equal
    # mass in both arms, capped by the smaller eligible pixel count.
    matched_bce = buckets((~near).ravel()*40 + 2*bin20 + y, 80, loss).reshape(2, 40, 2)
    mass = matched_bce[..., 0].min(axis=0)
    bce_total = np.sum(mass * divide(matched_bce[..., 1], matched_bce[..., 0]), axis=1)
    cal_mass = real[..., 0].min(axis=0)
    cal_error = np.abs(divide(real[..., 1]-real[..., 2], real[..., 0]))
    match = [mass.sum(), *bce_total, cal_mass.sum(), *(cal_error*cal_mass).sum(axis=1)]
    return region, real, np.asarray(r), np.asarray(match)


def self_check():
    p = np.array([[.8, .1, .7, .05], [.2, .95, .4, .99]] * 6)
    y = np.array([[1, 0, 0, 1], [1, 0, 1, 1]] * 6, dtype=bool)
    loss = -np.log(np.where(y, p, 1-p))
    region, cal, r, match = summarize(p, y, loss)
    assert np.allclose(region[:4].sum(0), region[4:].sum(0))
    assert np.isclose(region[:4, :, 1].sum(), loss.sum())
    assert cal[..., 0].sum() == p.size and np.isfinite(r).all()
    constant, _, r, match = summarize(np.full_like(p, .25), y, np.ones_like(p))
    assert constant[0, :, 0].sum() == 0 and not r.any() and not match.any()
    assert not boundary(np.ones((7, 7), bool), 2).any()
    mask = np.zeros((32,32), bool)
    mask[10:20,10:20] = True
    uniform_loss = np.full((32,32), .5)
    _, _, _, match = summarize(np.where(mask, .75, .25), mask, uniform_loss)
    assert match[0] > 0 and np.allclose(match[1:3], match[0] * .5)
