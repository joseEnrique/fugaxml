"""Generate the FugaxML logo SVGs (run from anywhere with matplotlib installed).

The mark is a shooting star: one data point passing through, leaving three
fading trails -- every instance of a stream is seen once and gone (fugax =
fleeting). The wordmark text is converted to paths with matplotlib so the SVG
does not depend on installed fonts.
"""
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MPath
from matplotlib.textpath import TextPath

HERE = Path(__file__).resolve().parent
A, B = "#FF5F3D", "#FFB238"  # ember orange -> amber


def text_d(s, size, x0, y0, weight="bold"):
    tp = TextPath((0, 0), s, size=size, prop=FontProperties(family="DejaVu Sans", weight=weight))
    out, verts, codes = [], tp.vertices, tp.codes
    i = 0
    while i < len(verts):
        c = codes[i]
        x, y = verts[i][0] + x0, y0 - verts[i][1]
        if c == MPath.MOVETO:
            out.append(f"M{x:.2f} {y:.2f}")
        elif c == MPath.LINETO:
            out.append(f"L{x:.2f} {y:.2f}")
        elif c == MPath.CURVE3:
            x2, y2 = verts[i + 1][0] + x0, y0 - verts[i + 1][1]
            out.append(f"Q{x:.2f} {y:.2f} {x2:.2f} {y2:.2f}")
            i += 1
        elif c == MPath.CURVE4:
            x2, y2 = verts[i + 1][0] + x0, y0 - verts[i + 1][1]
            x3, y3 = verts[i + 2][0] + x0, y0 - verts[i + 2][1]
            out.append(f"C{x:.2f} {y:.2f} {x2:.2f} {y2:.2f} {x3:.2f} {y3:.2f}")
            i += 2
        elif c == MPath.CLOSEPOLY:
            out.append("Z")
        i += 1
    return " ".join(out), tp.get_extents().width


def mark(ox=0, oy=0):
    """Shooting star in a 120x120 box: head at the upper right, three parallel
    motion trails down-left that fade out."""
    hx, hy, r = 86, 36, 19
    u = (-0.7071, 0.7071)  # direction of the trails (down-left)
    p = (0.7071, 0.7071)  # perpendicular offset
    g = [f'<g transform="translate({ox} {oy})">']
    for off, start, length, w in ((-15, 4, 46, 8), (15, 4, 58, 8), (0, 0, 80, 13)):
        x1 = hx + p[0] * off + u[0] * start
        y1 = hy + p[1] * off + u[1] * start
        x2, y2 = x1 + u[0] * length, y1 + u[1] * length
        g.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="url(#fx-trail)" '
                 f'stroke-width="{w}" stroke-linecap="round"/>')
    g.append(f'<circle cx="{hx}" cy="{hy}" r="{r}" fill="url(#fx-head)"/>')
    g.append("</g>")
    return "\n  ".join(g)


DEFS = f"""<defs>
    <linearGradient id="fx-trail" x1="1" y1="0" x2="0" y2="1">
      <stop offset="0" stop-color="{A}"/>
      <stop offset="1" stop-color="{A}" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="fx-head" x1="0" y1="1" x2="1" y2="0">
      <stop offset="0" stop-color="{A}"/>
      <stop offset="1" stop-color="{B}"/>
    </linearGradient>
  </defs>"""


def logo(text_color, ml_color):
    d1, w1 = text_d("Fugax", 64, 136, 88)
    d2, w2 = text_d("ML", 64, 136 + w1 + 6, 88, weight="normal")
    width = int(136 + w1 + 6 + w2 + 12)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} 124" width="{width}" height="124" role="img" aria-label="FugaxML">
  <title>FugaxML</title>
  {DEFS}
  {mark(4, 2)}
  <path d="{d1}" fill="{text_color}"/>
  <path d="{d2}" fill="{ml_color}"/>
</svg>
"""


def icon():
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="128" height="128" role="img" aria-label="FugaxML">
  <title>FugaxML</title>
  {DEFS}
  <rect width="128" height="128" rx="28" fill="#1B1F2A"/>
  {mark(4, 4)}
</svg>
"""


(HERE / "logo.svg").write_text(logo("#1B1F2A", A))
(HERE / "logo-dark.svg").write_text(logo("#F2F4F8", B))
(HERE / "icon.svg").write_text(icon())
print("written:", *(p.name for p in sorted(HERE.glob("*.svg"))))
