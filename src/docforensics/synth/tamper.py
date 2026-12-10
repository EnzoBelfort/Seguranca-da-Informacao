"""Geração programática de adulterações com máscara exata.

Todas as funções recebem a imagem JÁ adquirida (com histórico JPEG Q1) e devolvem
(imagem_adulterada, mascara_uint8 {0,255}, info).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .render import (DIGIT_KEYS, NAME_KEYS, H, W, FieldInfo, acquire, alternative_font, get_font,
                     make_avatar, random_identity, random_surname, render_document, span_rect)


def _clip_rect(r):
    x0, y0, x1, y1 = r
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def _digit_runs(value: str):
    runs, cur = [], []
    for k, ch in enumerate(value):
        if ch.isdigit():
            cur.append(k)
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)
    return runs


def _pick_digit_span(value: str, rng, max_len: int = 4):
    runs = _digit_runs(value)
    run = runs[int(rng.integers(len(runs)))]
    n = int(rng.integers(1, min(max_len, len(run)) + 1))
    start = run[0] + int(rng.integers(0, len(run) - n + 1))
    return start, start + n


def _new_digits(old: str, rng) -> str:
    while True:
        new = "".join(str(int(rng.integers(10))) for _ in old)
        if new != old:
            return new


def _digit_fields(meta):
    return [f for f in meta["fields"] if f.key in DIGIT_KEYS]


# ------------------------------------------------------------- edição de texto
def tamper_text_edit(img, meta, layout, rng):
    """Apaga parte de um campo (inpainting) e reescreve um valor novo, como num editor de imagens."""
    fields = meta["fields"]
    if rng.random() < 0.2:
        f = _pick_field(rng, [f for f in fields if f.key in NAME_KEYS])
        last = f.value.split(" ")[-1]
        i, j = len(f.value) - len(last), len(f.value)
        new = last
        while new == last:
            new = random_surname(rng)
    else:
        f = _pick_field(rng, _digit_fields(meta))
        i, j = _pick_digit_span(f.value, rng)
        new = _new_digits(f.value[i:j], rng)

    x0, y0, x1, y1 = _clip_rect(span_rect(f, i, j, pad=2))
    out = img.copy()
    gray = cv2.cvtColor(out[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY)
    ink = (gray < np.percentile(gray, 80) - 35).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((3, 3), np.uint8), iterations=2)
    hole = np.zeros((H, W), np.uint8)
    hole[y0:y1, x0:x1] = ink * 255
    out = cv2.inpaint(out, hole, 4, cv2.INPAINT_TELEA)

    font_name, size = f.font, f.size
    r = rng.random()
    variant = "same_font"
    if r < 0.25:
        size += int(rng.choice([-1, 1]))
        variant = "size_jitter"
    elif r < 0.4:
        font_name = alternative_font(f.font, rng)
        variant = "other_font"
    font = get_font(font_name, size)
    color = tuple(int(c) for c in np.clip(np.array(f.color) + rng.integers(-15, 16, 3), 0, 255))
    xn = f.x + get_font(f.font, f.size).getlength(f.value[:i]) + rng.uniform(-1, 1)
    yn = f.y + int(rng.integers(-1, 2))
    pil = Image.fromarray(out)
    d = ImageDraw.Draw(pil)
    d.text((xn, yn), new, font=font, fill=color)
    nb = d.textbbox((xn, yn), new, font=font)
    out = np.asarray(pil).copy()

    rx0, ry0 = min(x0, int(nb[0]) - 1), min(y0, int(nb[1]) - 1)
    rx1, ry1 = max(x1, int(np.ceil(nb[2])) + 1), max(y1, int(np.ceil(nb[3])) + 1)
    rx0, ry0, rx1, ry1 = _clip_rect((rx0, ry0, rx1, ry1))
    if rng.random() < 0.3:
        out[ry0:ry1, rx0:rx1] = cv2.GaussianBlur(out[ry0:ry1, rx0:rx1], (0, 0), 0.6)
    mask = np.zeros((H, W), np.uint8)
    mask[ry0:ry1, rx0:rx1] = 255
    return out, mask, {"field": f.key, "old": f.value[i:j], "new": new, "variant": variant}


def _pick_field(rng, fields):
    return fields[int(rng.integers(len(fields)))]


# ------------------------------------------------------------------ copy-move
def tamper_copy_move(img, meta, layout, rng):
    """Copia dígitos de outra posição do MESMO documento sobre um campo alvo."""
    cands = _digit_fields(meta)
    ft = _pick_field(rng, cands)
    i, j = _pick_digit_span(ft.value, rng, max_len=3)
    n = j - i
    tgt = _clip_rect(span_rect(ft, i, j, pad=1))
    sources = []
    for fs in cands:
        for run in _digit_runs(fs.value):
            for s in range(run[0], run[-1] - n + 2):
                if fs is ft and abs(s - i) < n:
                    continue
                if fs.value[s:s + n] == ft.value[i:j]:
                    continue
                sources.append((fs, s))
    if not sources:  # extremamente raro; aceita mesmo conteúdo
        sources = [(fs, run[0]) for fs in cands for run in _digit_runs(fs.value)
                   if len(run) >= n and not (fs is ft and run[0] == i)]
    fs, s = sources[int(rng.integers(len(sources)))]
    src = _clip_rect(span_rect(fs, s, s + n, pad=1))
    patch = img[src[1]:src[3], src[0]:src[2]].copy()
    th, tw = tgt[3] - tgt[1], tgt[2] - tgt[0]
    if patch.shape[:2] != (th, tw):
        patch = cv2.resize(patch, (tw, th), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.3:
        patch = np.clip(patch.astype(np.float32) * rng.uniform(0.95, 1.05) + rng.uniform(-5, 5),
                        0, 255).astype(np.uint8)
    out = img.copy()
    out[tgt[1]:tgt[3], tgt[0]:tgt[2]] = patch
    mask = np.zeros((H, W), np.uint8)
    mask[tgt[1]:tgt[3], tgt[0]:tgt[2]] = 255
    return out, mask, {"field": ft.key, "old": ft.value[i:j], "new": fs.value[s:s + n],
                       "variant": "same_field" if fs is ft else "other_field"}


# ------------------------------------------------------------------- splicing
def tamper_splice(img, meta, layout, rng):
    """Cola a foto ou um campo vindo de OUTRO documento (com histórico de compressão diferente)."""
    out = img.copy()
    mask = np.zeros((H, W), np.uint8)
    if rng.random() < 0.4:
        px, py, pw, ph = meta["photo"]
        s = rng.uniform(0.7, 1.3)
        donor = make_avatar(rng, max(16, int(pw * s)), max(16, int(ph * s)))
        donor = cv2.resize(donor, (pw, ph), interpolation=cv2.INTER_LINEAR)
        donor, q = acquire(donor, rng, q_range=(60, 95))
        out[py:py + ph, px:px + pw] = donor
        mask[py:py + ph, px:px + pw] = 255
        return out, mask, {"field": "foto", "old": "", "new": "", "variant": f"donor_q{q}"}

    donor_img, donor_meta = render_document(layout, random_identity(rng), rng)
    donor_img, q = acquire(donor_img, rng, q_range=(60, 95))
    keys = [f.key for f in meta["fields"] if f.key in DIGIT_KEYS + NAME_KEYS]
    key = keys[int(rng.integers(len(keys)))]
    ft = next(f for f in meta["fields"] if f.key == key)
    fd = next(f for f in donor_meta["fields"] if f.key == key)
    w = max(ft.bbox[2] - ft.x, fd.bbox[2] - fd.x) + 6
    rel_top = min(ft.bbox[1] - ft.y, fd.bbox[1] - fd.y) - 2
    rel_bot = max(ft.bbox[3] - ft.y, fd.bbox[3] - fd.y) + 2
    # retângulos destino/origem com o mesmo tamanho, recortados aos limites da imagem
    dst = [ft.x - 3, ft.y + rel_top, ft.x - 3 + w, ft.y + rel_bot]
    src = [fd.x - 3, fd.y + rel_top, fd.x - 3 + w, fd.y + rel_bot]
    for k, lim in ((0, 0), (1, 0)):
        cut = max(lim - dst[k], lim - src[k], 0)
        dst[k] += cut
        src[k] += cut
    for k, lim in ((2, W), (3, H)):
        cut = max(dst[k] - lim, src[k] - lim, 0)
        dst[k] -= cut
        src[k] -= cut
    out[dst[1]:dst[3], dst[0]:dst[2]] = donor_img[src[1]:src[3], src[0]:src[2]]
    mask[dst[1]:dst[3], dst[0]:dst[2]] = 255
    return out, mask, {"field": key, "old": ft.value, "new": fd.value, "variant": f"donor_q{q}"}


TAMPER_FNS = {
    "copy_move": tamper_copy_move,
    "splicing": tamper_splice,
    "text_edit": tamper_text_edit,
}
