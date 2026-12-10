"""Renderização procedural de documentos de identidade FICTÍCIOS.

Nenhum layout oficial é reproduzido: os modelos são genéricos, levam a marca d'água
"MODELO / SEM VALOR LEGAL" e todos os dados (nomes, datas, números, fotos) são sintéticos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1024, 640

# Fontes distribuídas com o matplotlib: idênticas no Windows, Linux e Colab.
_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT_FILES = {
    "sans": "DejaVuSans.ttf",
    "sans_bold": "DejaVuSans-Bold.ttf",
    "mono": "DejaVuSansMono.ttf",
    "mono_bold": "DejaVuSansMono-Bold.ttf",
    "serif": "DejaVuSerif.ttf",
    "serif_bold": "DejaVuSerif-Bold.ttf",
    "stix": "STIXGeneral.ttf",
    "stix_bold": "STIXGeneralBol.ttf",
}
REGULAR_FONTS = ["sans", "mono", "serif", "stix"]
BOLD_FONTS = ["sans_bold", "mono_bold", "serif_bold", "stix_bold"]


@lru_cache(maxsize=512)
def get_font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(_FONT_DIR / FONT_FILES[name]), size)


def alternative_font(name: str, rng: np.random.Generator) -> str:
    group = BOLD_FONTS if name in BOLD_FONTS else REGULAR_FONTS
    options = [f for f in group if f != name]
    return options[int(rng.integers(len(options)))]


# ---------------------------------------------------------------- identidades
FIRST = ["Ana", "Bruno", "Carla", "Daniel", "Eduarda", "Felipe", "Gabriela", "Heitor", "Isabela",
         "João", "Larissa", "Marcos", "Natália", "Otávio", "Paula", "Rafael", "Sofia", "Thiago",
         "Vitória", "Lucas", "Mariana", "Pedro", "Beatriz", "Gustavo", "Helena", "Igor", "Júlia",
         "Leonardo", "Manuela", "Nicolas"]
SUR = ["Silva", "Souza", "Oliveira", "Santos", "Pereira", "Lima", "Carvalho", "Ferreira",
       "Rodrigues", "Almeida", "Costa", "Gomes", "Martins", "Araújo", "Barbosa", "Ribeiro", "Rocha",
       "Dias", "Moreira", "Cardoso", "Teixeira", "Correia", "Mendes", "Nunes", "Moura", "Freitas",
       "Batista", "Pinto", "Campos", "Vieira"]
CITIES = ["Campinas/SP", "Recife/PE", "Curitiba/PR", "Salvador/BA", "Goiânia/GO", "Belém/PA",
          "Natal/RN", "Londrina/PR", "Uberlândia/MG", "Joinville/SC", "Manaus/AM", "Fortaleza/CE"]

DIGIT_KEYS = ("nascimento", "registro", "expedicao", "validade", "numero")
NAME_KEYS = ("nome", "filiacao")


def _pick(rng: np.random.Generator, seq):
    return seq[int(rng.integers(len(seq)))]


def random_name(rng: np.random.Generator) -> str:
    return f"{_pick(rng, FIRST)} {_pick(rng, SUR)} {_pick(rng, SUR)}".upper()


def random_surname(rng: np.random.Generator) -> str:
    return _pick(rng, SUR).upper()


def random_identity(rng: np.random.Generator) -> dict:
    def date(y0, y1):
        return int(rng.integers(1, 29)), int(rng.integers(1, 13)), int(rng.integers(y0, y1 + 1))

    def fmt(d):
        return f"{d[0]:02d}/{d[1]:02d}/{d[2]:04d}"

    birth = date(1950, 2007)
    issue = date(max(birth[2] + 16, 2005), 2025)
    valid = (issue[0], issue[1], issue[2] + 10)
    reg = (f"{rng.integers(10, 100)}.{rng.integers(100, 1000)}."
           f"{rng.integers(100, 1000)}-{rng.integers(0, 10)}")
    return {
        "nome": random_name(rng),
        "filiacao": random_name(rng),
        "nascimento": fmt(birth),
        "expedicao": fmt(issue),
        "validade": fmt(valid),
        "registro": reg,
        "numero": f"{int(rng.integers(0, 10**7)):07d}",
        "naturalidade": _pick(rng, CITIES).upper(),
    }


# -------------------------------------------------------------------- layouts
@dataclass(frozen=True)
class Layout:
    name: str
    title: str
    subtitle: str
    base: tuple
    accent: tuple
    pattern: str
    header: str  # band | line | none
    photo: tuple  # x, y, w, h
    fields: tuple  # (key, label, x, y)
    label_font: str
    value_font: str
    label_size: int
    value_size: int
    signature: tuple  # x, y, w, h


LAYOUTS = [
    Layout("identidade_a", "REPÚBLICA FICTÍCIA DE EXEMPLO", "CARTEIRA DE IDENTIDADE  •  MODELO",
           (232, 238, 246), (40, 80, 150), "guilloche", "band", (40, 130, 230, 300),
           (("nome", "NOME", 300, 120), ("filiacao", "FILIAÇÃO", 300, 200),
            ("nascimento", "DATA DE NASCIMENTO", 300, 280), ("naturalidade", "NATURALIDADE", 620, 280),
            ("registro", "REGISTRO GERAL", 300, 360), ("expedicao", "DATA DE EXPEDIÇÃO", 620, 360),
            ("validade", "VALIDADE", 300, 440)),
           "sans", "sans_bold", 15, 28, (620, 450, 360, 90)),
    Layout("cracha_universitario", "UNIVERSIDADE FICTÍCIA", "CRACHÁ DE IDENTIFICAÇÃO  •  MODELO",
           (230, 244, 232), (30, 120, 70), "lines", "line", (754, 120, 230, 300),
           (("nome", "NOME", 40, 130), ("registro", "MATRÍCULA", 40, 210),
            ("nascimento", "NASCIMENTO", 40, 290), ("validade", "VALIDADE", 340, 290),
            ("naturalidade", "NATURALIDADE", 40, 370), ("expedicao", "EMISSÃO", 340, 370)),
           "sans", "mono_bold", 15, 30, (40, 470, 420, 90)),
    Layout("carteira_estudantil", "ASSOCIAÇÃO FICTÍCIA DE ESTUDANTES", "CARTEIRA ESTUDANTIL  •  MODELO",
           (246, 240, 226), (180, 90, 30), "waves", "band", (60, 140, 210, 280),
           (("nome", "NOME", 310, 130), ("nascimento", "NASCIMENTO", 310, 215),
            ("registro", "Nº DE REGISTRO", 620, 215), ("naturalidade", "NATURALIDADE", 310, 300),
            ("expedicao", "EMISSÃO", 620, 300), ("filiacao", "FILIAÇÃO", 310, 385)),
           "sans", "serif_bold", 15, 28, (310, 480, 380, 85)),
    Layout("identidade_funcional", "ÓRGÃO FICTÍCIO DE EXEMPLO", "IDENTIDADE FUNCIONAL  •  MODELO",
           (228, 234, 240), (70, 70, 120), "rosette", "none", (774, 150, 210, 280),
           (("nome", "NOME", 50, 140), ("filiacao", "FILIAÇÃO", 50, 220),
            ("registro", "Nº FUNCIONAL", 50, 300), ("nascimento", "NASCIMENTO", 380, 300),
            ("expedicao", "EXPEDIÇÃO", 50, 380), ("validade", "VALIDADE", 380, 380)),
           "sans", "stix_bold", 15, 30, (50, 470, 400, 90)),
    Layout("registro_geral_b", "ESTADO FICTÍCIO DE EXEMPLO", "REGISTRO DE IDENTIDADE  •  MODELO",
           (244, 232, 238), (110, 50, 120), "grid", "band", (40, 120, 220, 290),
           (("nome", "NOME", 290, 120), ("nascimento", "NASCIMENTO", 290, 200),
            ("naturalidade", "NATURALIDADE", 560, 200), ("registro", "REGISTRO", 290, 280),
            ("numero", "Nº DOCUMENTO", 560, 280), ("filiacao", "FILIAÇÃO", 290, 360),
            ("expedicao", "EXPEDIÇÃO", 290, 440), ("validade", "VALIDADE", 560, 440)),
           "sans", "sans", 15, 28, (40, 500, 220, 80)),
    # Layout reservado para o teste de generalização (nunca visto no treino).
    Layout("cartao_associado", "CLUBE FICTÍCIO DE EXEMPLO", "CARTÃO DE ASSOCIADO  •  MODELO",
           (246, 244, 222), (20, 120, 120), "dots", "band", (764, 110, 220, 290),
           (("nome", "NOME", 40, 120), ("nascimento", "NASCIMENTO", 40, 200),
            ("registro", "Nº DE SÓCIO", 330, 200), ("filiacao", "FILIAÇÃO", 40, 280),
            ("naturalidade", "NATURALIDADE", 40, 360), ("expedicao", "ADMISSÃO", 330, 360),
            ("validade", "VALIDADE", 40, 440)),
           "sans", "mono", 15, 28, (420, 460, 300, 90)),
]
HELDOUT_LAYOUT = 5


@dataclass
class FieldInfo:
    key: str
    value: str
    font: str
    size: int
    x: int
    y: int
    bbox: tuple
    color: tuple


# ----------------------------------------------------------------- desenho
def _darker(c, f=0.7):
    return tuple(int(v * f) for v in c)


def make_background(layout: Layout, rng: np.random.Generator) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    base = np.array(layout.base, np.float32) + rng.uniform(-6, 6, 3)
    grad = (xx / W - 0.5) * rng.uniform(-14, 14) + (yy / H - 0.5) * rng.uniform(-14, 14)
    img = base[None, None, :] + grad[..., None]
    ph = rng.uniform(0, 2 * np.pi)
    p = layout.pattern
    if p == "guilloche":
        f = np.sin(xx / rng.uniform(16, 24) + 2.5 * np.sin(yy / rng.uniform(45, 65) + ph))
        m = np.clip(1 - np.abs(f) / 0.12, 0, 1)
    elif p == "waves":
        f = np.sin((yy + 18 * np.sin(xx / rng.uniform(40, 60) + ph)) / rng.uniform(7, 10))
        m = np.clip(1 - np.abs(f) / 0.15, 0, 1)
    elif p == "rosette":
        cx, cy = W * rng.uniform(0.4, 0.6), H * rng.uniform(0.4, 0.6)
        r = np.hypot(xx - cx, yy - cy)
        th = np.arctan2(yy - cy, xx - cx)
        f = np.sin(r / rng.uniform(5, 7) + 3 * np.sin(8 * th + ph))
        m = np.clip(1 - np.abs(f) / 0.15, 0, 1)
    elif p == "grid":
        s = rng.uniform(20, 28)
        m = ((np.abs(np.sin(np.pi * (xx + ph * 4) / s)) < 0.06)
             | (np.abs(np.sin(np.pi * (yy + ph * 4) / s)) < 0.06)).astype(np.float32)
    elif p == "dots":
        s = rng.uniform(12, 16)
        m = ((((xx + ph * 3) % s) - s / 2) ** 2 + (((yy + ph * 3) % s) - s / 2) ** 2
             < (s * 0.16) ** 2).astype(np.float32)
    else:  # lines
        s = rng.uniform(14, 20)
        m = (np.abs(np.sin(np.pi * (xx + yy + ph * 4) / s)) < 0.08).astype(np.float32)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 0.7)
    strength = rng.uniform(0.18, 0.3)
    acc = np.array(layout.accent, np.float32)
    img = img * (1 - strength * m[..., None]) + acc * strength * m[..., None]
    lf = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 3)
    lf = lf / (lf.std() + 1e-6) * rng.uniform(1.5, 3.0)
    hf = rng.normal(0, rng.uniform(1.0, 2.0), (H, W)).astype(np.float32)
    img += (lf + hf)[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def _watermark(img: Image.Image, layout: Layout, rng: np.random.Generator) -> Image.Image:
    big = Image.new("L", (int(W * 1.6), int(H * 1.6)), 0)
    d = ImageDraw.Draw(big)
    f = get_font("sans_bold", 34)
    txt = "MODELO  •  SEM VALOR LEGAL  •  DOCUMENTO FICTÍCIO  •  "
    for row, y in enumerate(range(0, big.height, 110)):
        d.text((-((row * 90) % 300) - 300, y), txt * 3, font=f, fill=255)
    big = big.rotate(float(rng.uniform(14, 22)), resample=Image.BILINEAR)
    left, top = (big.width - W) // 2, (big.height - H) // 2
    m = np.asarray(big.crop((left, top, left + W, top + H))).astype(np.float32) / 255
    m *= rng.uniform(0.07, 0.11)
    a = np.asarray(img).astype(np.float32)
    acc = np.array(layout.accent, np.float32)
    a = a * (1 - m[..., None]) + acc * m[..., None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


SKIN = [(241, 194, 167), (224, 172, 105), (198, 134, 66), (141, 85, 36), (255, 219, 172), (173, 116, 72)]
HAIR = [(30, 20, 15), (60, 40, 25), (110, 75, 40), (20, 20, 20), (150, 120, 80), (90, 90, 90)]


def make_avatar(rng: np.random.Generator, w: int, h: int) -> np.ndarray:
    """Retrato procedural (substitui fotos reais por questões de privacidade/LGPD)."""
    s = 2
    w2, h2 = w * s, h * s
    im = Image.new("RGB", (w2, h2), tuple(int(v) for v in rng.integers(150, 231, 3)))
    d = ImageDraw.Draw(im)
    skin = _pick(rng, SKIN)
    hair = _pick(rng, HAIR)
    shirt = tuple(int(v) for v in rng.integers(20, 200, 3))
    cx = w2 / 2 + rng.uniform(-0.04, 0.04) * w2
    d.ellipse([cx - 0.55 * w2, 0.78 * h2, cx + 0.55 * w2, 1.5 * h2], fill=shirt)
    d.rectangle([cx - 0.1 * w2, 0.6 * h2, cx + 0.1 * w2, 0.85 * h2], fill=_darker(skin, 0.9))
    hr = rng.uniform(0.25, 0.3)
    hy = rng.uniform(0.38, 0.44) * h2
    hh = rng.uniform(0.25, 0.29) * h2
    d.ellipse([cx - (hr + 0.04) * w2, hy - hh - 0.05 * h2, cx + (hr + 0.04) * w2,
               hy + hh * rng.uniform(0.2, 0.9)], fill=hair)
    d.ellipse([cx - hr * w2, hy - hh, cx + hr * w2, hy + hh], fill=skin)
    d.chord([cx - (hr + 0.02) * w2, hy - hh - 0.04 * h2, cx + (hr + 0.02) * w2, hy + hh * 0.3],
            start=180, end=360, fill=hair)
    ey = hy + rng.uniform(-0.02, 0.04) * h2
    ex, er = 0.1 * w2, 0.022 * w2
    for sgn in (-1, 1):
        d.ellipse([cx + sgn * ex - er, ey - er * 0.7, cx + sgn * ex + er, ey + er * 0.7], fill=(40, 30, 30))
    d.arc([cx - 0.08 * w2, hy + 0.08 * h2, cx + 0.08 * w2, hy + 0.16 * h2], start=20, end=160,
          fill=(120, 60, 60), width=max(2, int(0.008 * w2)))
    im = im.resize((w, h), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    light = 1 + rng.uniform(-0.12, 0.12) * (xx / w - 0.5) + rng.uniform(-0.08, 0.08) * (yy / h - 0.5)
    a = a * light[..., None]
    a = cv2.GaussianBlur(a, (0, 0), rng.uniform(0.6, 1.2))
    a += rng.normal(0, rng.uniform(2, 5), a.shape).astype(np.float32)
    return np.clip(a, 0, 255).astype(np.uint8)


def _signature(d: ImageDraw.ImageDraw, box, rng: np.random.Generator):
    x, y, w, h = box
    d.line([(x, y + h - 14), (x + w, y + h - 14)], fill=(120, 120, 120), width=1)
    d.text((x, y + h - 10), "ASSINATURA DO TITULAR", font=get_font("sans", 11), fill=(110, 110, 110))
    n = 80
    t = np.linspace(0, 1, n)
    xs = x + 10 + t * (w * rng.uniform(0.5, 0.9))
    ys = (y + h * 0.5 + np.cumsum(rng.normal(0, 2.5, n))
          + h * 0.18 * np.sin(t * rng.uniform(8, 16) * np.pi))
    ys = np.clip(ys, y + 4, y + h - 18)
    d.line(list(zip(xs.tolist(), ys.tolist())), fill=(30, 40, 110), width=2, joint="curve")


def _header(d: ImageDraw.ImageDraw, layout: Layout, dx: int, dy: int):
    if layout.header == "band":
        d.rectangle([0, 0, W, 95 + dy], fill=layout.accent)
        d.text((40 + dx, 16 + dy), layout.title, font=get_font("sans_bold", 30), fill=(255, 255, 255))
        d.text((40 + dx, 58 + dy), layout.subtitle, font=get_font("sans", 18), fill=(235, 235, 235))
    elif layout.header == "line":
        d.text((40 + dx, 16 + dy), layout.title, font=get_font("sans_bold", 30), fill=layout.accent)
        d.text((40 + dx, 56 + dy), layout.subtitle, font=get_font("sans", 18), fill=_darker(layout.accent))
        d.line([(30, 95 + dy), (W - 30, 95 + dy)], fill=layout.accent, width=3)
    else:
        d.text((50 + dx, 30 + dy), layout.title, font=get_font("stix_bold", 34), fill=layout.accent)
        d.text((50 + dx, 76 + dy), layout.subtitle, font=get_font("sans", 18), fill=_darker(layout.accent))


def render_document(layout: Layout, ident: dict, rng: np.random.Generator):
    """Retorna (imagem RGB uint8 HxWx3, metadados com posição de cada campo)."""
    img = Image.fromarray(make_background(layout, rng))
    img = _watermark(img, layout, rng)
    d = ImageDraw.Draw(img)
    dx, dy = (int(v) for v in rng.integers(-4, 5, size=2))
    _header(d, layout, dx, dy)

    px, py, pw, ph = layout.photo
    px, py = px + dx, py + dy
    img.paste(Image.fromarray(make_avatar(rng, pw, ph)), (px, py))
    d.rectangle([px - 2, py - 2, px + pw + 1, py + ph + 1], outline=layout.accent, width=2)

    lf = get_font(layout.label_font, layout.label_size)
    vf = get_font(layout.value_font, layout.value_size)
    fields = []
    for key, label, x, y in layout.fields:
        jx, jy = (int(v) for v in rng.integers(-2, 3, size=2))
        x, y = x + dx + jx, y + dy + jy
        d.text((x, y), label, font=lf, fill=_darker(layout.accent))
        vy = y + layout.label_size + 6
        color = tuple(int(c) for c in np.clip(np.array([25, 25, 35]) + rng.integers(-10, 11, 3), 0, 255))
        value = ident[key]
        d.text((x, vy), value, font=vf, fill=color)
        bbox = tuple(int(v) for v in d.textbbox((x, vy), value, font=vf))
        fields.append(FieldInfo(key, value, layout.value_font, layout.value_size, x, vy, bbox, color))

    sx, sy, sw, sh = layout.signature
    _signature(d, (sx + dx, sy + dy, sw, sh), rng)
    return np.asarray(img).copy(), {"fields": fields, "photo": (px, py, pw, ph)}


def jpeg(img: np.ndarray, q: int) -> np.ndarray:
    """Compressão/descompressão JPEG (libjpeg do OpenCV), entrada/saída RGB uint8."""
    ok, enc = cv2.imencode(".jpg", np.ascontiguousarray(img[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    assert ok
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)[..., ::-1].copy()


def acquire(img: np.ndarray, rng: np.random.Generator, q_range=(75, 98)):
    """Simula a captura/emissão original do documento: leve desfoque, ruído e JPEG (Q1)."""
    a = img.astype(np.float32)
    s = rng.uniform(0, 0.9)
    if s > 0.25:
        a = cv2.GaussianBlur(a, (0, 0), s)
    a += rng.normal(0, rng.uniform(0.5, 2.5), a.shape).astype(np.float32)
    q = int(rng.integers(q_range[0], q_range[1] + 1))
    return jpeg(np.clip(a, 0, 255).astype(np.uint8), q), q


def span_rect(f: FieldInfo, i: int, j: int, pad: int = 2):
    """Retângulo (x0, y0, x1, y1) que cobre os caracteres value[i:j] do campo."""
    font = get_font(f.font, f.size)
    x0 = f.x + font.getlength(f.value[:i])
    x1 = f.x + font.getlength(f.value[:j])
    return (int(math.floor(x0)) - pad, f.bbox[1] - pad, int(math.ceil(x1)) + pad, f.bbox[3] + pad)
