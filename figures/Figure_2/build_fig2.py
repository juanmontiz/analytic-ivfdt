"""Assemble Figure 2 (a-f) from the panel PDFs into one A4-width SVG with readable text.

Pipeline per panel:
  PDF --(inkscape)--> plain SVG (text kept as <text>, DejaVu Sans)
  brain panels: non-text content rasterised to PNG (vector mesh is ~60 MB)
  every <text> enlarged about an anchor that keeps its alignment
  (right-aligned ticks grow left, left-aligned grow right, 45 deg labels stay
  pinned at the tick, rotated axis labels pushed clear of the tick column).
Layout: rows a|b, c|d, e|f, total width FIG_W_MM, equal heights within a row.

Usage: python3 build_fig2.py <svg_dir> <out.svg>
"""
import base64
import io
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image

SVG_NS = 'http://www.w3.org/2000/svg'
XLINK = 'http://www.w3.org/1999/xlink'
PX_PER_MM = 96 / 25.4          # inkscape user unit = 1/96 in
PT_PER_MM = 72 / 25.4

FIG_W_MM = 180.0
GAP_MM = 2.0                   # horizontal gap between panels in a row
LABEL_W_MM = 3.5               # strip left of each panel holding its letter
ROW_GAP_MM = 2.0
TOP_PAD_MM = 1.0
LABEL_PT = 9.0                 # panel letter

# target final font sizes (pt) by original matplotlib size
def target_pt(orig_pt, n_chars):
    if orig_pt >= 11.5:
        return 7.5                     # titles
    if orig_pt < 9.5:
        return 6.0                     # star annotations inside p-value cells
    return 7.0                         # tick / axis / legend labels

PANELS = ['2a', '2b', '2c', '2d', '2e', '2f']
RASTER = {'2e', '2f'}
LEFT_ALIGNED_COLUMNS = {'2e', '2f'}   # colorbar tick column sits mid-figure
# texts dropped from the figure (stated in the caption instead)
DROP_TEXT = {'2e': ['subject mean'], '2f': ['subject mean']}
PARSER = etree.XMLParser(huge_tree=True, remove_blank_text=False)


# ---------------------------------------------------------------- geometry
def parse_transform(s):
    M = np.eye(3)
    if not s:
        return M
    for name, args in re.findall(r'(\w+)\s*\(([^)]*)\)', s):
        v = [float(x) for x in re.split(r'[\s,]+', args.strip()) if x]
        if name == 'matrix':
            T = np.array([[v[0], v[2], v[4]], [v[1], v[3], v[5]], [0, 0, 1]])
        elif name == 'translate':
            T = np.array([[1, 0, v[0]], [0, 1, v[1] if len(v) > 1 else 0], [0, 0, 1]])
        elif name == 'scale':
            sy = v[1] if len(v) > 1 else v[0]
            T = np.diag([v[0], sy, 1.0])
        else:
            raise ValueError(name)
        M = M @ T
    return M


def fmt_matrix(M):
    return 'matrix({:.6g},{:.6g},{:.6g},{:.6g},{:.6g},{:.6g})'.format(
        M[0, 0], M[1, 0], M[0, 1], M[1, 1], M[0, 2], M[1, 2])


def parent_ctm(el):
    M = np.eye(3)
    for a in reversed(list(el.iterancestors())):
        M = M @ parse_transform(a.get('transform'))
    return M


def query_bboxes(svg_path):
    out = subprocess.run(['inkscape', '--query-all', str(svg_path)],
                         capture_output=True, text=True, check=True).stdout
    bb = {}
    for line in out.splitlines():
        p = line.split(',')
        if len(p) == 5:
            bb[p[0]] = tuple(float(x) for x in p[1:])
    return bb


# ---------------------------------------------------------------- panel prep
def font_size(text_el):
    return max(float(x) for x in
               re.findall(r'font-size:([\d.]+)px', etree.tostring(text_el).decode()))


RHO_ADV = 0.635                # DejaVu Sans Oblique advance of rho, in em


def _png_from_href(el):
    return Image.open(io.BytesIO(base64.b64decode(el.get(f'{{{XLINK}}}href').split(',', 1)[1])))


def flatten_masked_images(root):
    """Composite masked images (matplotlib imshow with NaN cells) onto white and drop
    the mask: PDF viewers smooth the soft mask and leave dark halos at cell edges."""
    masks = {m.get('id'): m for m in root.iter(f'{{{SVG_NS}}}mask')}
    for img in root.iter(f'{{{SVG_NS}}}image'):
        ref = re.fullmatch(r'url\(#([^)]+)\)', img.get('mask') or '')
        if not ref:
            continue
        mask = masks[ref.group(1)]
        alpha = _png_from_href(mask.find(f'{{{SVG_NS}}}image')).convert('L')
        rgb = _png_from_href(img).convert('RGB')
        white = Image.new('RGB', rgb.size, 'white')
        out = Image.composite(rgb, white, alpha.resize(rgb.size))
        buf = io.BytesIO(); out.save(buf, 'PNG')
        img.set(f'{{{XLINK}}}href', 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode())
        del img.attrib['mask']
        mask.getparent().remove(mask)


def restore_rho(root, svg_path):
    """Inkscape turns the Type3 mathtext glyph rho into a loose path that would not
    scale with its label; replace it by a text rho before the 'brk' subscript."""
    bb = query_bboxes(svg_path)
    paths = {p.get('id'): p for p in root.iter(f'{{{SVG_NS}}}path')}
    for t in root.iter(f'{{{SVG_NS}}}text'):
        spans = list(t.iter(f'{{{SVG_NS}}}tspan'))
        if not spans or spans[0].text != 'brk':
            continue
        tx, ty, tw, th = bb[t.get('id')]
        for pid, (px, py, pw, ph) in bb.items():
            before_h = py < ty + th and py + ph > ty and abs(px + pw - tx) < 4      # title
            before_v = px < tx + tw and px + pw > tx and abs(py - (ty + th)) < 4    # y label
            if pid in paths and pw < 15 and ph < 15 and (before_h or before_v):
                paths[pid].getparent().remove(paths[pid])
        sub_fs = float(re.search(r'font-size:([\d.]+)px', spans[0].get('style')).group(1))
        fs = sub_fs / 0.7                       # matplotlib subscript = 0.7 x base size
        rho = etree.Element(f'{{{SVG_NS}}}tspan')
        rho.text = '\u03c1'
        rho.set('style', re.sub(r'font-size:[\d.]+px', f'font-size:{fs:.4g}px',
                                spans[0].get('style')) + ';font-style:italic')
        rho.set('x', f'{-RHO_ADV * fs:.4g}')
        rho.set('y', f'{-0.164 * fs:.4g}')      # base line sits above the subscript
        spans[0].addprevious(rho)


def rasterise_non_text(svg_path, work):
    """Replace all non-text drawing by one embedded PNG; return new svg path."""
    tree = etree.parse(str(svg_path), PARSER)
    root = tree.getroot()
    texts = list(root.iter(f'{{{SVG_NS}}}text'))
    for t in texts:
        t.getparent().remove(t)
    notext = work / (svg_path.stem + '_notext.svg')
    tree.write(str(notext))
    png = work / (svg_path.stem + '_bg.png')
    subprocess.run(['inkscape', str(notext), '--export-type=png', '--export-area-page',
                    '--export-dpi=300', f'--export-filename={png}'],
                   check=True, capture_output=True)
    W, H = root.get('width'), root.get('height')
    new = etree.Element(f'{{{SVG_NS}}}svg', nsmap={None: SVG_NS, 'xlink': XLINK})
    for k in ('width', 'height', 'viewBox'):
        new.set(k, root.get(k))
    img = etree.SubElement(new, f'{{{SVG_NS}}}image')
    img.set('x', '0'); img.set('y', '0'); img.set('width', W); img.set('height', H)
    img.set('preserveAspectRatio', 'none')
    img.set(f'{{{XLINK}}}href', 'data:image/png;base64,' +
            base64.b64encode(png.read_bytes()).decode())
    # put texts back with their absolute transforms
    tree2 = etree.parse(str(svg_path), PARSER)
    for t in tree2.getroot().iter(f'{{{SVG_NS}}}text'):
        M = parent_ctm(t) @ parse_transform(t.get('transform'))
        t.set('transform', fmt_matrix(M))
        new.append(t)
    out = work / (svg_path.stem + '_r.svg')
    etree.ElementTree(new).write(str(out))
    return out


class Panel:
    def __init__(self, name, svg_path):
        self.name = name
        self.path = svg_path
        self.tree = etree.parse(str(svg_path), PARSER)
        root = self.tree.getroot()
        restore_rho(root, svg_path)
        flatten_masked_images(root)
        for t in list(root.iter(f'{{{SVG_NS}}}text')):
            if any(m in ''.join(t.itertext()) for m in DROP_TEXT.get(name, [])):
                t.getparent().remove(t)
        svg_path = svg_path.with_name(svg_path.stem + '_fixed.svg')
        self.tree.write(str(svg_path))
        vb = [float(x) for x in root.get('viewBox').split()]
        self.page = np.array([vb[0], vb[1], vb[0] + vb[2], vb[1] + vb[3]])  # x0 y0 x1 y1
        bb = query_bboxes(svg_path)
        self.texts = []
        for t in root.iter(f'{{{SVG_NS}}}text'):
            x, y, w, h = bb[t.get('id')]
            M = parse_transform(t.get('transform'))
            ang = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
            ctm = parent_ctm(t) @ M
            fs_pt = font_size(t) * np.hypot(ctm[0, 0], ctm[1, 0]) * 0.75
            self.texts.append(dict(el=t, box=np.array([x, y, x + w, y + h]), ang=ang,
                                   fs=fs_pt, orig_tf=t.get('transform') or '',
                                   s=''.join(t.itertext())))
        self._classify()

    def _classify(self):
        horiz = [d for d in self.texts if abs(d['ang']) < 1]
        tol = 0.8
        for d in self.texts:
            x0, y0, x1, y1 = d['box']
            if abs(abs(d['ang']) - 45) < 2:
                d['align'] = 'tr'                      # rotated tick: pinned at tick end
                continue
            if abs(abs(d['ang']) - 90) < 2:
                d['align'] = 'vlabel'
                continue
            same_r = [o for o in horiz if o is not d and abs(o['box'][2] - x1) < tol]
            mark = d['s'].strip().strip('()')
            star = set(mark) <= set('*') or mark == 'n.s.'
            # glyph side bearings shift a legend 'n.s.' ~1 px off its column
            tol_l = 2.0 if star else tol
            same_l = [o for o in horiz if o is not d and abs(o['box'][0] - x0) < tol_l]
            if star and d['fs'] < 9.5:
                d['align'] = 'c'                       # inside p-value cells
            elif same_r and same_l:
                if self.name in LEFT_ALIGNED_COLUMNS:
                    d['align'] = 'l'
                else:
                    mid = (self.page[0] + self.page[2]) / 2
                    d['align'] = 'r' if x1 < mid else 'l'
            elif same_r:
                d['align'] = 'r'
            elif same_l:
                d['align'] = 'l'
            elif star:
                d['align'] = 'cb'                      # above significance brackets
            else:
                d['align'] = 'title' if d['fs'] >= 11.5 else 'c'

    def enlarge(self, scale_pt_per_px, avail_w_px):
        """Set text transforms for a panel drawn at scale_pt_per_px; return content bbox."""
        for d in self.texts:
            x0, y0, x1, y1 = d['box']
            k = max(1.0, target_pt(d['fs'], len(d['s'])) / (d['fs'] * scale_pt_per_px / 0.75))
            if d['align'] == 'title':                     # keep inside panel width
                k = max(1.0, min(k, 0.98 * avail_w_px / (x1 - x0)))
            cy = (y0 + y1) / 2
            above = ((x0 + x1) / 2, y1 + 0.3 * (y1 - y0))  # grows upward, clear of lines below
            P = {'r': (x1, cy), 'l': (x0, cy), 'c': ((x0 + x1) / 2, cy),
                 'cb': above, 'title': above,
                 'tr': (x1, y0), 'vlabel': ((x0 + x1) / 2, cy)}[d['align']]
            d['k'], d['P'] = k, np.array(P)
            d['new'] = np.array([P[0] + (x0 - P[0]) * k, P[1] + (y0 - P[1]) * k,
                                 P[0] + (x1 - P[0]) * k, P[1] + (y1 - P[1]) * k])
            d['shift'] = np.zeros(2)
        self._push_vlabels()
        box = self.page.copy()
        for d in self.texts:
            nb = d['new'] + np.r_[d['shift'], d['shift']]
            box[:2] = np.minimum(box[:2], nb[:2]); box[2:] = np.maximum(box[2:], nb[2:])
            M = (np.array([[1, 0, d['shift'][0]], [0, 1, d['shift'][1]], [0, 0, 1]]) @
                 np.array([[1, 0, d['P'][0]], [0, 1, d['P'][1]], [0, 0, 1]]) @
                 np.diag([d['k'], d['k'], 1]) @
                 np.array([[1, 0, -d['P'][0]], [0, 1, -d['P'][1]], [0, 0, 1]]))
            pinv = np.linalg.inv(parent_ctm(d['el']))
            L = pinv @ M @ parent_ctm(d['el'])          # same move in parent coords
            d['el'].set('transform', fmt_matrix(L @ parse_transform(d['orig_tf'])))
        return box

    def _push_vlabels(self):
        """Keep the original gap between a vertical axis label and its tick-label column."""
        horiz = [d for d in self.texts if d['align'] in ('r', 'l')]
        for v in (d for d in self.texts if d['align'] == 'vlabel'):
            vx0, vy0, vx1, vy1 = v['box']
            near = [d for d in horiz                         # the adjacent tick column
                    if min(abs(d['box'][0] - vx1), abs(vx0 - d['box'][2])) < 40]
            if not near:
                continue
            left_of = [d for d in near if d['box'][0] >= vx1 - 1]
            right_of = [d for d in near if d['box'][2] <= vx0 + 1]
            if left_of:     # label sits left of ticks: move left
                gap = (min(d['box'][0] for d in left_of) - vx1) * v['k']
                edge = min(d['new'][0] for d in left_of)
                v['shift'][0] = (edge - gap) - v['new'][2]
            elif right_of:  # label right of ticks (colorbar): move right
                gap = (vx0 - max(d['box'][2] for d in right_of)) * v['k']
                edge = max(d['new'][2] for d in right_of)
                v['shift'][0] = (edge + gap) - v['new'][0]

    def as_group_string(self, prefix):
        root = self.tree.getroot()
        s = ''.join(etree.tostring(c).decode() for c in root)
        s = re.sub(r'\sxmlns(:\w+)?="[^"]*"', '', s)
        s = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{prefix}{m.group(1)}"', s)
        s = re.sub(r'url\(#([^)]+)\)', lambda m: f'url(#{prefix}{m.group(1)})', s)
        s = re.sub(r'href="#([^"]+)"', lambda m: f'href="#{prefix}{m.group(1)}"', s)
        return s


# ---------------------------------------------------------------- layout
def layout(panels):
    rows = [('2a', '2b'), ('2c', '2d'), ('2e', '2f')]
    boxes = {n: p.page.copy() for n, p in panels.items()}
    for _ in range(8):                                   # fixed point: scale <-> bbox
        place = {}
        y = TOP_PAD_MM
        for row in rows:
            ar = [(boxes[n][2] - boxes[n][0]) / (boxes[n][3] - boxes[n][1]) for n in row]
            h = (FIG_W_MM - GAP_MM * (len(row) - 1) - LABEL_W_MM * len(row)) / sum(ar)
            x = 0.0
            for n, a in zip(row, ar):
                w = a * h
                place[n] = (x + LABEL_W_MM, y, w, h)
                x += LABEL_W_MM + w + GAP_MM
            y += h + ROW_GAP_MM
        new = {}
        for n, p in panels.items():
            w_mm = place[n][2]
            pt_per_px = w_mm * PT_PER_MM / (boxes[n][2] - boxes[n][0])
            new[n] = p.enlarge(pt_per_px, avail_w_px=boxes[n][2] - boxes[n][0])
        if all(np.allclose(new[n], boxes[n], atol=0.05) for n in panels):
            break
        boxes = new
    return place, boxes, y - ROW_GAP_MM


def main(svg_dir, out):
    svg_dir = Path(svg_dir)
    work = svg_dir / 'work'; work.mkdir(exist_ok=True)
    panels = {}
    for n in PANELS:
        src = svg_dir / f'{n}.svg'
        if n in RASTER:
            r = work / f'{n}_r.svg'
            src = r if r.exists() else rasterise_non_text(src, work)
        panels[n] = Panel(n, src)
    place, boxes, H = layout(panels)
    parts = []
    for n in PANELS:
        x, y, w, h = place[n]
        b = boxes[n]
        parts.append(
            f'<svg x="{x:.4f}" y="{y:.4f}" width="{w:.4f}" height="{h:.4f}" '
            f'viewBox="{b[0]:.3f} {b[1]:.3f} {b[2]-b[0]:.3f} {b[3]-b[1]:.3f}" '
            f'overflow="visible" id="panel_{n[1]}">{panels[n].as_group_string(n[1] + "_")}</svg>')
        parts.append(
            f'<text x="{x - LABEL_W_MM:.3f}" y="{y + LABEL_PT / PT_PER_MM * 0.8:.3f}" '
            f'style="font-family:\'DejaVu Sans\',Arial,sans-serif;font-weight:bold;'
            f'font-size:{LABEL_PT / PT_PER_MM:.4f}px" id="label_{n[1]}">{n[1]}</text>')
    doc = (f'<?xml version="1.0" encoding="UTF-8"?>\n'
           f'<svg xmlns="{SVG_NS}" xmlns:xlink="{XLINK}" width="{FIG_W_MM}mm" '
           f'height="{H:.3f}mm" viewBox="0 0 {FIG_W_MM} {H:.3f}">\n'
           f'<rect width="100%" height="100%" fill="#ffffff"/>\n' + '\n'.join(parts) + '\n</svg>\n')
    Path(out).write_text(doc)
    for n in PANELS:
        x, y, w, h = place[n]
        ks = [d['k'] for d in panels[n].texts]
        print(f'{n}: {w:6.1f} x {h:5.1f} mm at ({x:5.1f},{y:5.1f}); text k {min(ks):.2f}-{max(ks):.2f}')
    print(f'figure: {FIG_W_MM} x {H:.1f} mm')


if __name__ == '__main__':
    main(*sys.argv[1:])
