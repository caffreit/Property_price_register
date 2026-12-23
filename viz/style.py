"""Shared look for the public posters, video and map: pale paper, dark slate ink, one price ramp."""

from pathlib import Path

import numpy as np
from PIL import ImageFont

ROOT = Path(__file__).parent.parent
RELIEF = ROOT.parent / "relief-maps"
FONTS = ROOT / "assets" / "fonts"
PAPER, INK, MUTED, SEA = "#E8EBE9", "#1B2A30", "#53656A", "#D3DCDD"
TEAL, PLUM = "#1D6D87", "#872368"
# price (EUR) -> colour, cheap to dear
RAMP = [(250_000, "#F7E9B8"), (350_000, "#F6D661"), (450_000, "#F0B923"), (575_000, "#E58A27"),
        (725_000, "#D0512F"), (900_000, "#A82848"), (1_150_000, "#641436")]


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def ramp(price):
    x = np.log([p for p, _ in RAMP]); c = np.array([rgb(h) for _, h in RAMP]); lp = np.log(np.maximum(price, 1))
    return np.stack([np.interp(lp, x, c[:, k]) for k in range(3)], -1)


def font(size, weight=400, display=False):
    f = ImageFont.truetype(str(FONTS / ("Bricolage.ttf" if display else "Instrument.ttf")), size)
    ax = f.get_variation_axes()
    want = {"Weight": weight, "Width": 100, "Optical size": min(96, max(12, size / 2))}
    f.set_variation_by_axes([want[(a["name"].decode() if isinstance(a["name"], bytes) else a["name"])] for a in ax])
    return f
