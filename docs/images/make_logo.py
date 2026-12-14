"""Generate the Sweetsplat logo (docs/images/logo.svg).

21 soft gaussian dots (splats / pointillism) form a round disc. The right two
columns sit at another depth and are shifted down: only from the sweet spot
would the two halves line up (forced perspective / anamorphosis).

    python3 docs/images/make_logo.py docs/images/logo.svg
"""

import sys

cx, cy, step, r = 256, 256, 62, 36
cols = [3, 5, 5, 5, 3]
shift = [0, 0, 0, 30, 30]
pal = ["#ffd23f", "#ffa62b", "#ff6b3d", "#ff3d7f", "#d94cff", "#7b5cff", "#3d8bff", "#2ec4ff", "#35e0a1"]

grads = "".join(
    f'<radialGradient id="g{i}"><stop offset="0" stop-color="{c}"/>'
    f'<stop offset="0.42" stop-color="{c}" stop-opacity="0.9"/>'
    f'<stop offset="1" stop-color="{c}" stop-opacity="0"/></radialGradient>'
    for i, c in enumerate(pal)
)
dots = []
for ci, n in enumerate(cols):
    x = cx + (ci - 2) * step
    for ri in range(n):
        row = ri + (5 - n) // 2  # 0..4
        y = cy + (row - 2) * step + shift[ci]
        k = ci + row  # diagonal: warm top-left -> cool bottom-right
        dots.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="url(#g{k})"/>')

svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" width="512" height="512">
  <defs>{grads}</defs>
  <rect width="512" height="512" rx="112" fill="#0b0b0f"/>
  {"".join(dots)}
</svg>
"""

with open(sys.argv[1] if len(sys.argv) > 1 else "logo.svg", "w") as f:
    f.write(svg)
