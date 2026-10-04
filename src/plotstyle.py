"""Plotting style and export for the paper's figures.

Journal requirements (D3AI article template, "Preparing Graphics"): TIFF or JPEG accepted, scalable vector formats
(SVG, EPS, PS) greatly preferred, all fonts embedded, figures usable in grayscale.

Every figure is therefore
  * laid out at exactly the full text width of the template (17.5 cm), with one sans-serif family and three sizes;
  * drawn without transparency and without rasterised layers, so that the SVG, EPS and PDF files are pure vector;
  * exported as SVG (text converted to outlines, the SVG equivalent of embedded fonts), EPS and PDF (TrueType fonts
    embedded), plus TIFF (LZW) and PNG at 600 dpi;
  * written with fixed metadata (no time stamp) and a fixed SVG id salt, so reruns produce identical files;
  * checked after export (see check_svg).
"""
import os, re
import xml.etree.ElementTree as ET
import matplotlib as mpl
from matplotlib.transforms import Bbox

WIDTH_CM = 17.5
WIDTH_IN = WIDTH_CM/2.54           # full text width of the D3AI template
C = dict(dap="#0072B2", pe="#E69F00", ct="#009E73", margin="#D55E00", other="#555555", light="#BBBBBB",
         dev="#E3E3E3", dev2="#EFEFEF", conf="#DCEBF5", conf2="#EAF3FA", event="#F6D3BF")
PAD_IN = 0.04

def apply_style(sizes=(8, 7, 6)):
    base, small, tick = sizes
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": base, "axes.titlesize": base, "axes.labelsize": base,
                         "legend.fontsize": small, "xtick.labelsize": tick, "ytick.labelsize": tick,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7, "lines.linewidth": 1.1,
                         "savefig.dpi": 600, "figure.dpi": 150, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "path", "svg.hashsalt": "d3ai-figures", "svg.image_inline": True,
                         "axes.titlelocation": "left", "legend.frameon": False, "mathtext.fontset": "dejavusans"})

def panel_letter(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="right")

def _fit_width(fig, target_in=WIDTH_IN, iters=6):
    """Shrink the canvas until the tight bounding box (incl. labels outside the axes) fits the text width, then
    return a bounding box of exactly the text width, centred on the content."""
    for _ in range(iters):
        fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(PAD_IN)
        excess = bb.width - target_in
        if excess <= 1e-3: break
        w, h = fig.get_size_inches(); fig.set_size_inches(w - excess*1.02, h)
    fig.canvas.draw(); bb = fig.get_tightbbox(fig.canvas.get_renderer()).padded(PAD_IN)
    x0 = bb.x0 - (target_in - bb.width)/2
    return Bbox.from_bounds(x0, bb.y0, target_in, bb.height)

def save_all(fig, path_noext, title=None, tight=True):
    """Write SVG, EPS and PDF (vector) and PNG and TIFF (600 dpi), all exactly 17.5 cm wide."""
    os.makedirs(os.path.dirname(path_noext), exist_ok=True)
    for a in fig.findobj(lambda o: hasattr(o, "get_rasterized") and o.get_rasterized()): a.set_rasterized(False)
    if tight: box = _fit_width(fig)
    else: fig.set_size_inches(WIDTH_IN, fig.get_size_inches()[1]); box = Bbox.from_bounds(0, 0, WIDTH_IN, fig.get_size_inches()[1])   # canvas already laid out at the text width
    kw = dict(bbox_inches=box, pad_inches=0)
    fig.savefig(path_noext + ".svg", format="svg", metadata={"Date": None, "Title": title or os.path.basename(path_noext)}, **kw)
    fig.savefig(path_noext + ".pdf", format="pdf", metadata={"CreationDate": None, "ModDate": None, "Title": title or os.path.basename(path_noext)}, **kw)
    fig.savefig(path_noext + ".eps", format="eps", **kw)
    fig.savefig(path_noext + ".png", dpi=600, **kw)
    from PIL import Image
    im = Image.open(path_noext + ".png"); im.load()
    rgb = Image.new("RGB", im.size, "white"); rgb.paste(im, mask=im.split()[-1] if im.mode == "RGBA" else None)
    rgb.save(path_noext + ".tif", compression="tiff_lzw", dpi=(600, 600))
    rgb.save(path_noext + ".png", dpi=(600, 600))
    return check_svg(path_noext + ".svg")

def check_svg(path, width_cm=WIDTH_CM, tol_cm=0.02):
    """Fail if the SVG is not valid XML, contains live text (fonts not converted to outlines), embedded raster
    images or transparency, or is not exactly the text width."""
    t = open(path, encoding="utf-8").read(); root = ET.fromstring(t); ns = "{http://www.w3.org/2000/svg}"
    w = float(re.match(r"([\d.]+)pt", root.get("width")).group(1))/72*2.54
    h = float(re.match(r"([\d.]+)pt", root.get("height")).group(1))/72*2.54
    info = dict(file=os.path.basename(path), width_cm=round(w, 2), height_cm=round(h, 2), kb=round(os.path.getsize(path)/1024),
                text=len(root.findall(f".//{ns}text")), images=len(root.findall(f".//{ns}image")),
                alpha=len(re.findall(r"(?:fill|stroke)-opacity:\s*0?\.\d", t)), date=("<dc:date>" in t))
    problems = [k for k, bad in [("width", abs(w - width_cm) > tol_cm), ("live text", info["text"] > 0), ("raster image", info["images"] > 0),
                                  ("transparency", info["alpha"] > 0), ("time stamp", info["date"])] if bad]
    if problems: raise ValueError(f"{info['file']}: {', '.join(problems)} ({info})")
    return info
