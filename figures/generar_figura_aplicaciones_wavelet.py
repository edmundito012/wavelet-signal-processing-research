import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ============================================================
# Carpeta de salida
# ============================================================

OUT = os.environ.get("WAVELET_FIGURE_DIR", "results/generated/figures")
os.makedirs(OUT, exist_ok=True)

# ============================================================
# Estilo general
# ============================================================

plt.rcParams.update({
    "font.size": 12,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
})


def add_box(ax, x, y, w, h, title, text, lw=1.5):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=lw,
        edgecolor="black",
        facecolor="#f8f8f8"
    )
    ax.add_patch(box)

    ax.text(
        x + w / 2,
        y + h * 0.66,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold"
    )

    ax.text(
        x + w / 2,
        y + h * 0.34,
        text,
        ha="center",
        va="center",
        fontsize=9.8,
        linespacing=1.25
    )


def add_arrow(ax, x1, y1, x2, y2):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>",
        mutation_scale=17,
        linewidth=1.15,
        color="black",
        alpha=0.8,
        shrinkA=6,
        shrinkB=8
    )
    ax.add_patch(arrow)


# ============================================================
# Figura
# ============================================================

fig, ax = plt.subplots(figsize=(15, 8.5))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

# Título superior
ax.text(
    0.5,
    0.955,
    "Aplicaciones de la Transformada Wavelet",
    ha="center",
    va="center",
    fontsize=21,
    fontweight="bold"
)

ax.text(
    0.5,
    0.912,
    "Análisis localizado en tiempo, frecuencia y escala",
    ha="center",
    va="center",
    fontsize=13
)

# Caja central
center_x, center_y = 0.5, 0.50
center_w, center_h = 0.28, 0.17

center_box = FancyBboxPatch(
    (center_x - center_w / 2, center_y - center_h / 2),
    center_w,
    center_h,
    boxstyle="round,pad=0.025,rounding_size=0.035",
    linewidth=2.2,
    edgecolor="black",
    facecolor="#eeeeee"
)
ax.add_patch(center_box)

ax.text(
    center_x,
    center_y + 0.035,
    "Transformada Wavelet",
    ha="center",
    va="center",
    fontsize=16,
    fontweight="bold"
)

ax.text(
    center_x,
    center_y - 0.035,
    "Representación\nmultirresolución",
    ha="center",
    va="center",
    fontsize=11.5,
    linespacing=1.25
)

# Cajas exteriores mejor distribuidas
boxes = [
    {
        "xy": (0.06, 0.72),
        "size": (0.24, 0.13),
        "title": "ECG biomédico",
        "text": "Denoising\npicos R\ncomplejo QRS",
        "anchor": "right"
    },
    {
        "xy": (0.38, 0.73),
        "size": (0.24, 0.13),
        "title": "Telecomunicaciones",
        "text": "Interferencias\ntransitorios\nmodulación",
        "anchor": "bottom"
    },
    {
        "xy": (0.70, 0.72),
        "size": (0.24, 0.13),
        "title": "Compresión de imagen",
        "text": "Representación sparse\nbordes\nJPEG2000",
        "anchor": "left"
    },
    {
        "xy": (0.06, 0.43),
        "size": (0.24, 0.13),
        "title": "Audio",
        "text": "Ataques rápidos\narmónicos\nreducción de ruido",
        "anchor": "right"
    },
    {
        "xy": (0.70, 0.43),
        "size": (0.24, 0.13),
        "title": "Visión artificial",
        "text": "Texturas\ncontornos\ndetalles locales",
        "anchor": "left"
    },
    {
        "xy": (0.06, 0.17),
        "size": (0.24, 0.13),
        "title": "Detección de fallos",
        "text": "Impulsos\nvibraciones\nanomalías",
        "anchor": "right"
    },
    {
        "xy": (0.38, 0.12),
        "size": (0.24, 0.13),
        "title": "Radar y sonar",
        "text": "Ecos\npulsos\nlocalización",
        "anchor": "top"
    },
    {
        "xy": (0.70, 0.17),
        "size": (0.24, 0.13),
        "title": "Análisis multiescala",
        "text": "Tendencias lentas\ndetalles rápidos\nestructuras locales",
        "anchor": "left"
    },
]

for b in boxes:
    x, y = b["xy"]
    w, h = b["size"]
    add_box(ax, x, y, w, h, b["title"], b["text"])

# Flechas menos invasivas
for b in boxes:
    x, y = b["xy"]
    w, h = b["size"]
    anchor = b["anchor"]

    if anchor == "right":
        x1, y1 = x + w, y + h / 2
        x2, y2 = center_x - center_w / 2, center_y
    elif anchor == "left":
        x1, y1 = x, y + h / 2
        x2, y2 = center_x + center_w / 2, center_y
    elif anchor == "bottom":
        x1, y1 = x + w / 2, y
        x2, y2 = center_x, center_y + center_h / 2
    elif anchor == "top":
        x1, y1 = x + w / 2, y + h
        x2, y2 = center_x, center_y - center_h / 2
    else:
        x1, y1 = x + w / 2, y + h / 2
        x2, y2 = center_x, center_y

    add_arrow(ax, x1, y1, x2, y2)

# Texto inferior
bottom_box = FancyBboxPatch(
    (0.18, 0.025),
    0.64,
    0.07,
    boxstyle="round,pad=0.018,rounding_size=0.02",
    linewidth=1.2,
    edgecolor="black",
    facecolor="white"
)
ax.add_patch(bottom_box)

ax.text(
    0.5,
    0.06,
    "Las wavelets son especialmente útiles cuando la información relevante aparece localizada\n"
    "en tiempo, frecuencia o escala.",
    ha="center",
    va="center",
    fontsize=11.5,
    linespacing=1.25
)

# Guardar
path = os.path.join(OUT, "aplicaciones_wavelet_mapa.png")
plt.tight_layout()
plt.savefig(path, bbox_inches="tight", dpi=300)
plt.close()

print(f"Guardado: {path}")
