import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = os.environ.get("WAVELET_FIGURE_DIR", "results/generated/figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.size": 13,
    "axes.titlesize": 18,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})


def add_box(ax, x, y, w, h, title, body):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.035,rounding_size=0.03",
        linewidth=1.6,
        edgecolor="black",
        facecolor="white"
    )
    ax.add_patch(box)

    ax.text(
        x + w / 2, y + h * 0.68,
        title,
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold"
    )

    ax.text(
        x + w / 2, y + h * 0.35,
        body,
        ha="center",
        va="center",
        fontsize=12
    )


def add_arrow(ax, x1, y1, x2, y2):
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="->",
        mutation_scale=22,
        linewidth=1.8,
        color="black"
    )
    ax.add_patch(arrow)


fig, ax = plt.subplots(figsize=(15, 6))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

ax.text(
    0.5, 0.93,
    "Resumen comparativo de las transformadas analizadas",
    ha="center",
    va="center",
    fontsize=20,
    fontweight="bold"
)

y = 0.42
w = 0.19
h = 0.30

xs = [0.04, 0.29, 0.54, 0.79]

add_box(
    ax, xs[0], y, w, h,
    "Fourier",
    "Espectro global\nAlta resolución frecuencial\nSin localización temporal"
)

add_box(
    ax, xs[1], y, w, h,
    "STFT",
    "Tiempo-frecuencia\nVentana fija\nResolución constante"
)

add_box(
    ax, xs[2], y, w, h,
    "CWT",
    "Tiempo-escala\nResolución adaptable\nEventos transitorios"
)

add_box(
    ax, xs[3], y, w, h,
    "DWT",
    "Multirresolución\nCoeficientes sparse\nFiltrado y compresión"
)

for i in range(3):
    add_arrow(ax, xs[i] + w + 0.025, y + h / 2, xs[i + 1] - 0.025, y + h / 2)

ax.text(
    0.5, 0.22,
    "De una representación frecuencial global a una representación localizada, multiescala y eficiente",
    ha="center",
    va="center",
    fontsize=15
)

ax.text(
    0.5, 0.12,
    "Conclusión experimental: Fourier y Butterworth son muy eficaces para análisis global y filtrado clásico;\n"
    "Wavelet aporta ventajas cuando importan la localización temporal, la estructura local y la compresión.",
    ha="center",
    va="center",
    fontsize=12
)

path = os.path.join(OUT, "resumen_comparativo_transformadas.png")
plt.tight_layout()
plt.savefig(path, bbox_inches="tight", dpi=300)
plt.close()

print(f"Guardado: {path}")
