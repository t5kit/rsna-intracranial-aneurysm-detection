"""README の図（SVG）を作る。データは使わず、スコアは README の表の値を書き写したもの。

    python docs/images/make_figures.py

出力（このファイルと同じフォルダ）:
- banner.svg                       見出しの画像（背景つき。ライト・ダークどちらでも同じ）
- architecture-{light,dark}.svg    推論の流れ
- scores-{light,dark}.svg          fold 0 のスコアの伸び
"""

from __future__ import annotations

import math
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent
FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"

# 色（dataviz の既定パレット。ダークは同じ色相をダークの面に合わせたもの）
THEMES = {
    "light": {
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e5e5e5",
        "surface": "#ffffff",  # 図の背景（GitHub のテーマと違う方が表示されても読めるように、背景を必ず塗る）
        "box": "#f6f8fa",
        "stroke": "#d0d7de",
        "blue": "#257de0",
        "blue_fill": "#e8f1fc",
        "orange": "#f47230",
        "orange_fill": "#fdeee6",
        "aqua": "#00a888",
        "aqua_fill": "#e3f6f1",
        "dot": "#9c9c9c",
    },
    "dark": {
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#30363d",
        "surface": "#0d1117",
        "box": "#161b22",
        "stroke": "#30363d",
        "blue": "#338ced",
        "blue_fill": "#132a45",
        "orange": "#e76624",
        "orange_fill": "#3a2216",
        "aqua": "#00a888",
        "aqua_fill": "#0f2f29",
        "dot": "#6e6e6e",
    },
}


def esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, *, size=14, fill, weight=400, anchor="start", extra=""):
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
        f'text-anchor="{anchor}" {extra}>{esc(s)}</text>'
    )


def svg(w, h, body, title, desc="", theme=None):
    bg = []
    if theme:  # 背景を塗る（ブラウザがライト・ダークの選び方を間違えても文字が読める）
        c = THEMES[theme]
        bg = [
            f'<rect x="0.5" y="0.5" width="{w - 1}" height="{h - 1}" rx="12" fill="{c["surface"]}" '
            f'stroke="{c["stroke"]}"/>'
        ]
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        f'font-family="{FONT}" role="img" aria-labelledby="t d">\n'
        f'<title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>\n'
        + "\n".join(bg + body)
        + "\n</svg>\n"
    )


# ---------------------------------------------------------------- banner
def banner() -> str:
    w, h = 1280, 320
    rnd = random.Random(7)
    body = [
        "<defs>",
        '<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0" stop-color="#0b1a33"/><stop offset="1" stop-color="#123a63"/></linearGradient>',
        '<radialGradient id="glow" cx="0.5" cy="0.5" r="0.5">'
        '<stop offset="0" stop-color="#ffb37a" stop-opacity="0.95"/>'
        '<stop offset="0.35" stop-color="#f47230" stop-opacity="0.55"/>'
        '<stop offset="1" stop-color="#f47230" stop-opacity="0"/></radialGradient>',
        "</defs>",
        f'<rect width="{w}" height="{h}" rx="16" fill="url(#bg)"/>',
    ]
    # 右側：脳の輪郭（楕円）と、枝分かれする血管の線（絵としてのイメージ。実データではない）
    cx, cy = 1000, 165
    body.append(
        f'<ellipse cx="{cx}" cy="{cy}" rx="210" ry="128" fill="none" stroke="#5b8fd1" '
        'stroke-opacity="0.35" stroke-width="2"/>'
    )
    body.append(
        f'<ellipse cx="{cx}" cy="{cy}" rx="170" ry="100" fill="none" stroke="#5b8fd1" '
        'stroke-opacity="0.18" stroke-width="1.5" stroke-dasharray="4 6"/>'
    )

    def branch(x, y, ang, length, width, depth):
        if depth == 0 or length < 8:
            return
        x2 = x + length * math.cos(ang)
        y2 = y + length * math.sin(ang)
        mx = (x + x2) / 2 + rnd.uniform(-10, 10)
        my = (y + y2) / 2 + rnd.uniform(-10, 10)
        op = 0.35 + 0.12 * depth
        body.append(
            f'<path d="M{x:.1f},{y:.1f} Q{mx:.1f},{my:.1f} {x2:.1f},{y2:.1f}" fill="none" '
            f'stroke="#8fc1ff" stroke-opacity="{min(op, 0.95):.2f}" stroke-width="{width:.1f}" '
            'stroke-linecap="round"/>'
        )
        for d in (-0.45, 0.4):
            branch(x2, y2, ang + d + rnd.uniform(-0.2, 0.2), length * 0.72, width * 0.7, depth - 1)

    # 下から入る2本の太い血管が、左右に枝分かれする
    branch(cx - 40, cy + 120, -math.pi / 2 - 0.35, 70, 5, 5)
    branch(cx + 40, cy + 120, -math.pi / 2 + 0.35, 70, 5, 5)
    branch(cx, cy + 125, -math.pi / 2, 60, 4, 4)
    # 小さなふくらみ（動脈瘤のイメージ）と、検出を表す円
    ax, ay = cx + 62, cy - 18
    body.append(f'<circle cx="{ax}" cy="{ay}" r="38" fill="url(#glow)"/>')
    body.append(f'<circle cx="{ax}" cy="{ay}" r="7" fill="#ffd2b0"/>')
    body.append(
        f'<circle cx="{ax}" cy="{ay}" r="24" fill="none" stroke="#ffb37a" stroke-width="2" '
        'stroke-dasharray="5 4"/>'
    )

    # 左側：タイトル
    body += [
        text(72, 118, "rsna-aneurysm", size=58, fill="#ffffff", weight=700),
        text(
            74,
            162,
            "Intracranial aneurysm detection from CTA / MRA / MRI",
            size=24,
            fill="#c9d8ee",
        ),
        text(
            74,
            194,
            "2.5D CNN ensemble  ·  pip install  ·  one command per step",
            size=20,
            fill="#8fa9cc",
        ),
    ]
    # スコアのバッジ
    bx, by = 74, 228
    body += [
        f'<rect x="{bx}" y="{by}" width="292" height="46" rx="23" fill="#f47230"/>',
        text(
            bx + 146,
            by + 30,
            "Kaggle Private LB 0.804",
            size=20,
            fill="#ffffff",
            weight=700,
            anchor="middle",
        ),
        f'<rect x="{bx + 306}" y="{by}" width="208" height="46" rx="23" fill="none" stroke="#5b8fd1" stroke-width="1.5"/>',
        text(bx + 410, by + 30, "Apache-2.0", size=19, fill="#c9d8ee", anchor="middle"),
    ]
    return svg(
        w,
        h,
        body,
        "rsna-aneurysm",
        "Banner: an illustrated brain outline with branching vessels and a highlighted aneurysm. Kaggle Private LB 0.804.",
    )


# ---------------------------------------------------------------- architecture
def box(x, y, w, h, *, fill, stroke, rx=10, sw=1.5):
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def arrow(x1, y1, x2, y2, color, *, curve=False):
    if curve:
        mx = (x1 + x2) / 2
        d = f"M{x1},{y1} C{mx},{y1} {mx},{y2} {x2},{y2}"
    else:
        d = f"M{x1},{y1} L{x2},{y2}"
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" marker-end="url(#arrow)"/>'


def lines(x, y, rows, *, fill, size=13, gap=18, anchor="middle", weight=400):
    return [
        text(x, y + i * gap, r, size=size, fill=fill, anchor=anchor, weight=weight)
        for i, r in enumerate(rows)
    ]


def architecture(theme: str) -> str:
    c = THEMES[theme]
    w, h = 1200, 470
    body = [
        "<defs>",
        f'<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M0,0 L10,5 L0,10 z" fill="{c["muted"]}"/></marker>',
        "</defs>",
    ]
    mid = 215

    # 1. DICOM
    x1, bw = 20, 150
    body.append(box(x1, mid - 55, bw, 110, fill=c["box"], stroke=c["stroke"]))
    # スライスの重なり（絵）
    for i in range(4):
        body.append(
            f'<rect x="{x1 + 38 + i * 7}" y="{mid - 40 + i * 5}" width="46" height="34" rx="3" '
            f'fill="{c["box"]}" stroke="{c["muted"]}" stroke-width="1.2"/>'
        )
    body += lines(
        x1 + bw / 2, mid + 30, ["DICOM series", "CTA / MRA / MRI"], fill=c["text"], size=13
    )
    body.append(arrow(x1 + bw, mid, 205, mid, c["muted"]))

    # 2. 前処理
    x2, bw2 = 205, 190
    body.append(box(x2, mid - 75, bw2, 150, fill=c["box"], stroke=c["stroke"]))
    body += lines(x2 + bw2 / 2, mid - 45, ["Preprocess"], fill=c["text"], size=15, weight=700)
    body += lines(
        x2 + bw2 / 2,
        mid - 18,
        [
            "crop to head bounding box",
            "resample to 96 slices",
            "256 × 256 px, uint8",
            "(on the fly at inference)",
        ],
        fill=c["muted"],
        size=12.5,
    )
    body.append(arrow(x2 + bw2, mid - 20, 450, 120, c["muted"], curve=True))
    body.append(arrow(x2 + bw2, mid + 20, 450, 330, c["muted"], curve=True))

    # 3. 2 つのモデル
    def model(y, color, fill, name, enc, enc_note, pool, pool_note):
        bx, bwm, bh = 450, 440, 140
        out = [box(bx, y - bh / 2, bwm, bh, fill=fill, stroke=color, sw=2)]
        out.append(text(bx + 16, y - bh / 2 + 24, name, size=14, fill=c["text"], weight=700))
        # 3 スライス → encoder → pooling → 14 logits
        sx = bx + 18
        for i in range(3):
            out.append(
                f'<rect x="{sx + i * 6}" y="{y - 22 + i * 5}" width="40" height="30" rx="3" fill="{c["box"]}" '
                f'stroke="{c["muted"]}" stroke-width="1.1"/>'
            )
        out += lines(
            sx + 26, y + 38, ["z-1, z, z+1", "→ 3 channels"], fill=c["muted"], size=11, gap=14
        )
        ex = bx + 100
        out.append(box(ex, y - 32, 140, 64, fill=c["box"], stroke=color, rx=8))
        out += lines(ex + 70, y - 8, [enc, enc_note], fill=c["text"], size=12.5, gap=18)
        out.append(arrow(sx + 62, y, ex - 2, y, c["muted"]))
        px = ex + 168
        out.append(box(px, y - 32, 128, 64, fill=c["box"], stroke=color, rx=8))
        out += lines(px + 64, y - 8, [pool, pool_note], fill=c["text"], size=12.5, gap=18)
        out.append(arrow(ex + 140, y, px - 2, y, c["muted"]))
        out.append(text(ex + 154, y - 40, "per slice", size=11, fill=c["muted"], anchor="middle"))
        return out

    body += model(
        120,
        c["blue"],
        c["blue_fill"],
        "exp016  ·  two-stage",
        "EfficientNet-B2",
        "frozen (from exp015)",
        "BiGRU over",
        "slices + max",
    )
    body += model(
        330,
        c["aqua"],
        c["aqua_fill"],
        "exp017  ·  single stage",
        "EfficientNet-B3",
        "trained end to end",
        "max over",
        "slices",
    )
    body.append(text(670, 237, "each × 5 folds", size=12.5, fill=c["muted"], anchor="middle"))

    # 4. TTA ＋ 平均
    tx, tw = 935, 115
    body.append(arrow(890, 120, tx, mid - 10, c["muted"], curve=True))
    body.append(arrow(890, 330, tx, mid + 10, c["muted"], curve=True))
    body.append(box(tx, mid - 80, tw, 160, fill=c["orange_fill"], stroke=c["orange"], sw=2))
    body += lines(tx + tw / 2, mid - 52, ["TTA + mean"], fill=c["text"], size=14, weight=700)
    body += lines(
        tx + tw / 2,
        mid - 26,
        ["flip L↔R", "× zoom", "0.9 / 1.0 / 1.1", "= 6 views", "× 10 models"],
        fill=c["muted"],
        size=12.5,
    )
    body.append(arrow(tx + tw, mid, 1075, mid, c["muted"]))

    # 5. 出力
    ox = 1075
    body.append(box(ox, mid - 60, 110, 120, fill=c["box"], stroke=c["stroke"]))
    body += lines(ox + 55, mid - 30, ["14 probs"], fill=c["text"], size=14, weight=700)
    body += lines(
        ox + 55, mid - 6, ["Aneurysm", "Present", "+ 13 locations"], fill=c["muted"], size=12
    )

    # 下の注記
    body.append(
        text(
            20,
            h - 22,
            "Training also uses an auxiliary per-slice loss from the aneurysm locations; inference uses only the series head.",
            size=12.5,
            fill=c["muted"],
        )
    )
    return svg(
        w,
        h,
        body,
        "Inference pipeline",
        "DICOM series are preprocessed, scored by two 2.5D CNNs (exp016, exp017) with 5 folds each, combined with flip and zoom TTA, and averaged into 14 probabilities.",
        theme=theme,
    )


# ---------------------------------------------------------------- scores
# README の「結果」の表（fold 0）。best=True は採用した流れ（その時点のベスト）
SCORES = [
    ("exp000", 0.635, "metadata LR"),
    ("exp001", 0.656, "2.5D B0"),
    ("exp002", 0.663, ""),
    ("exp003", 0.663, ""),
    ("exp004", 0.709, "aux loss pos weight"),
    ("exp005", 0.705, ""),
    ("exp006", 0.738, "8 epochs"),
    ("exp007", 0.744, ""),
    ("exp008", 0.753, ""),
    ("exp009", 0.762, ""),
    ("+flip TTA", 0.771, ""),
    ("exp010", 0.771, ""),
    ("exp011", 0.757, ""),
    ("exp012", 0.774, ""),
    ("exp013", 0.783, "stronger aug"),
    ("exp014", 0.786, ""),
    ("exp015", 0.788, ""),
    ("exp016", 0.794, ""),
    ("exp017", 0.792, ""),
    ("016+017", 0.811, "ensemble"),
    ("+zoom TTA", 0.820, "zoom TTA"),
]


def scores(theme: str) -> str:
    c = THEMES[theme]
    w, h = 1000, 430
    left, right, top, bottom = 64, 24, 56, 92
    pw, ph = w - left - right, h - top - bottom
    lo, hi = 0.60, 0.84
    n = len(SCORES)

    def X(i):
        return left + pw * (i + 0.5) / n

    def Y(v):
        return top + ph * (hi - v) / (hi - lo)

    body = [text(left, 30, "Fold-0 score by experiment", size=17, fill=c["text"], weight=700)]
    body.append(
        text(
            left,
            48,
            "dots: each experiment  ·  line: best so far  ·  each step changes one thing",
            size=12.5,
            fill=c["muted"],
        )
    )
    # グリッドと軸
    for v in (0.60, 0.65, 0.70, 0.75, 0.80):
        y = Y(v)
        body.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" stroke="{c["grid"]}" stroke-width="1"/>'
        )
        body.append(text(left - 10, y + 4, f"{v:.2f}", size=12, fill=c["muted"], anchor="end"))
    # 最良の値の階段
    best, pts = -1.0, []
    for i, (_, v, _) in enumerate(SCORES):
        best = max(best, v)
        pts.append((i, best))
    d = f"M{X(0) - pw / n / 2:.1f},{Y(pts[0][1]):.1f}"
    for i, b in pts:
        d += f" H{X(i):.1f} V{Y(b):.1f}"
    d += f" H{X(n - 1) + pw / n / 2:.1f}"
    body.append(
        f'<path d="{d}" fill="none" stroke="{c["blue"]}" stroke-width="2" stroke-linejoin="round"/>'
    )
    # 点
    best = -1.0
    for i, (name, v, label) in enumerate(SCORES):
        is_best = v > best
        best = max(best, v)
        col = c["blue"] if is_best else c["dot"]
        r = 5 if is_best else 4
        last = i == n - 1
        if last:
            body.append(
                f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="7" fill="{c["orange"]}" stroke="{c["box"]}" stroke-width="2"/>'
            )
        else:
            body.append(
                f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="{r}" fill="{col}" stroke="{c["box"]}" stroke-width="2"/>'
            )
        if label:
            s = f"{v:.3f}" if last else f"{v:.3f} {label}"
            if i == 0:  # 最初の点は線とぶつからないよう下に置く
                body.append(text(X(i) - 6, Y(v) + 24, s, size=12, fill=c["text"]))
            else:
                anchor = "end" if i >= n - 2 else "middle"
                dx = -4 if i == n - 2 else 0
                body.append(
                    text(
                        X(i) + dx,
                        Y(v) - 14,
                        s,
                        size=12.5 if last else 12,
                        fill=c["text"],
                        anchor=anchor if not last else "middle",
                        weight=700 if last else 400,
                    )
                )
        # x 軸のラベル（斜め）
        body.append(
            f'<text x="{X(i):.1f}" y="{h - bottom + 16}" font-size="11.5" fill="{c["muted"]}" text-anchor="end" '
            f'transform="rotate(-40 {X(i):.1f} {h - bottom + 16})">{esc(name)}</text>'
        )
    return svg(
        w,
        h,
        body,
        "Fold-0 score by experiment",
        "Fold-0 score rises from 0.635 (metadata logistic regression) to 0.820 (exp016 + exp017 ensemble with zoom TTA).",
        theme=theme,
    )


def main() -> None:
    (OUT / "banner.svg").write_text(banner(), encoding="utf-8")
    for t in THEMES:
        (OUT / f"architecture-{t}.svg").write_text(architecture(t), encoding="utf-8")
        (OUT / f"scores-{t}.svg").write_text(scores(t), encoding="utf-8")
    print("wrote", sorted(p.name for p in OUT.glob("*.svg")))


if __name__ == "__main__":
    main()
