import numpy as np

from docforensics.degrade import EVAL_CONDITIONS, apply_condition
from docforensics.features import build_input, n_channels
from docforensics.metrics import PixelAccumulator, f1_iou, image_score
from docforensics.synth.generate import TAMPERS
from docforensics.synth.render import LAYOUTS, H, W, acquire, random_identity, render_document
from docforensics.synth.tamper import TAMPER_FNS


def test_render_and_tamper_all_layouts():
    for li, layout in enumerate(LAYOUTS):
        for t in TAMPERS:
            rng = np.random.default_rng([li, len(t)])
            img, meta = render_document(layout, random_identity(rng), rng)
            assert img.shape == (H, W, 3) and img.dtype == np.uint8
            img, _ = acquire(img, rng)
            out, mask, info = TAMPER_FNS[t](img, meta, layout, rng)
            assert out.shape == img.shape
            assert mask.any(), (layout.name, t)
            changed = np.abs(out.astype(int) - img.astype(int)).sum(-1) > 0
            # toda alteração relevante deve estar dentro da máscara
            assert (changed & (mask == 0)).sum() == 0, (layout.name, t)


def test_features_and_conditions():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 96, 3), dtype=np.uint8)
    mask = np.zeros((64, 96), bool)
    mask[10:20, 10:30] = True
    for c in EVAL_CONDITIONS:
        o, m = apply_condition(img, mask, c, rng)
        assert o.shape[:2] == m.shape
    x = build_input(img, ["rgb", "ela", "srm"])
    assert x.shape == (n_channels(["rgb", "ela", "srm"]), 64, 96) and x.dtype == np.float32


def test_metrics():
    acc = PixelAccumulator()
    m = np.zeros((10, 10), bool)
    m[:5] = True
    acc.update(m.astype(np.float32) * 0.9 + 0.05, m)
    assert abs(acc.auc() - 1.0) < 1e-6
    assert abs(acc.prf(0.5)[2] - 1.0) < 1e-6
    assert f1_iou(5, 0, 5) == (2 * 5 / 15, 0.5)
    assert abs(image_score(np.ones((32, 32)) * 0.3) - 0.3) < 1e-6
