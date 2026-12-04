"""Assemble Figure 3 from the panel PDFs into one A4-width SVG with readable text.

Adapted from Figure_2/build_fig2.py.
Pipeline per panel:
  PDF --(inkscape)--> plain SVG (text kept as <text>, DejaVu Sans)
  mathtext glyphs that inkscape cannot map to text (minus, em dash, arrow, tilde,
  overbar, phi) come out as small filled paths; each is attached to the nearest
  <text> and moves/scales with it
  every <text> enlarged about an anchor that keeps its alignment
  panel whitespace cropped to the drawn content
Layout (heatmap + chord diagram per condition, HCP left, sleep right):
  3a1 3a2 | 3c1 3c2   (REST1 | W)
  3b1 3b2 | 3d1 3d2   (SOCIAL | N3)
        3e1           (HCP influence / susceptibility profile)
        3e2           (Wake-Sleep influence / susceptibility profile)
row widths FIG_W_MM (or ROW_W_MM), equal heights within a row.

Usage: python3 build_fig3.py <svg_dir> <out.svg> [grid|vertical]
  vertical: single column (89 mm), one condition per row
    a1 a2 / b1 b2 / c1 c2 / d1 d2 / e1 / e2
  <svg_dir> holds 3a1.svg ... 3e2.svg made with
  inkscape <panel>.pdf --export-type=svg --export-plain-svg --export-filename=<svg_dir>/<id>.svg
  (chord panels 3a2 ... 3d2 from chords/<id>.pdf, re-plotted by make_chords.py with
  bigger nodes and short network names)
"""
import re
import subprocess
import sys
import tempfile
from xml.sax.saxutils import escape
from pathlib import Path

import numpy as np
from lxml import etree

SVG_NS = 'http://www.w3.org/2000/svg'
XLINK = 'http://www.w3.org/1999/xlink'
PX_PER_MM = 96 / 25.4          # inkscape user unit = 1/96 in
PT_PER_MM = 72 / 25.4

FIG_W_MM = 180.0
GAP_MM = 1.5                   # horizontal gap between panels in a row
LABEL_W_MM = 3.0               # strip left of each panel holding its letter
ROW_GAP_MM = 2.0
TOP_PAD_MM = 1.0
LABEL_PT = 9.0                 # panel letter
CROP_PAD_PX = 3.0              # margin kept around the drawn content of a panel

PAIR_GAP_MM = 4.0              # extra gap between the HCP and sleep pairs of a row

ROWS = [('3a1', '3a2', '3c1', '3c2'), ('3b1', '3b2', '3d1', '3d2'), ('3e1',), ('3e2',)]
ROW_W_MM = {2: 140.0, 3: 140.0}   # narrower rows, centred (default FIG_W_MM)
PANELS = [n for row in ROWS for n in row]
# panel height as a fraction of its row height (vertically centred)
REL_H = {}
# panels cropped to a common horizontal extent, so their subplots stay aligned
SHARE_X = [('3e1', '3e2'), ('3a1', '3b1'), ('3a2', '3b2'), ('3c1', '3d1'), ('3c2', '3d2')]
# panel letter drawn at the top left of each panel (None: no letter)
LABELS = {'3a1': 'a', '3b1': 'b', '3c1': 'c', '3d1': 'd', '3e1': 'e', '3e2': None,
          '3a2': None, '3b2': None, '3c2': None, '3d2': None}
# condition named once per heatmap + chord pair, centred above it
PAIR_TITLES = {('3a1', '3a2'): 'REST1 (HCP)', ('3c1', '3c2'): 'W (sleep)',
               ('3b1', '3b2'): 'SOCIAL (HCP)', ('3d1', '3d2'): 'N3 (sleep)'}
COL_TITLE_PT = 8.0
HEADER_MM = 3.5                # strip above a row holding PAIR_TITLES
# texts dropped from the figure (regex on the text string): long titles go to the
# caption, the condition name goes to PAIR_TITLES, colorbar labels go to the caption
DROP_TEXT = {}
for n in ('3a1', '3b1', '3c1', '3d1'):
    DROP_TEXT[n] = ['subject median', r'^\(positive', 'z-scored current']
for n in ('3a2', '3b2', '3c2', '3d2'):
    DROP_TEXT[n] = ['Directed network flux', '^(REST1|SOCIAL|W|N3)$', 'net flux magnitude']
# suptitle and subplot titles repeat those of 3e1
DROP_TEXT['3e2'] = ['Influence vs susceptibility', r'\(structural\)', r'^Dynamical', r'source /']
# 3e1 subplot titles are too wide for the shrunk matrices: redrawn on two lines (E_TITLES)
DROP_TEXT['3e1'] = [r'\(structural\)', r'^Dynamical', r'source /',
                    'Influence vs susceptibility']         # suptitle: in the caption
# matrix width of these panels matches that of the reference panel's heatmap
MATCH_MATRIX = {'3e1': '3a1'}
# drawn at the same mm per px as (and, in a grid row, at the x of) the given panel;
# the top a-d row has no x tick labels, so it is shorter than the row below
SAME_SCALE = {'3e2': '3e1', '3a1': '3b1', '3a2': '3b2', '3c1': '3d1', '3c2': '3d2'}
ALIGN_TO = {'3e2': '3e1'}         # subplots shifted so their matrices sit under 3e1's
SPREAD_PX = {'3e1': 90.0}         # extra gap between subplots, room for colorbar labels
FIT_CBAR = {'3e2'}                # colorbars squeezed onto their (2-row) matrix height
# two-line titles centred over each matrix of a panel, left to right; each line is
# (segments, overline) with segment kinds '' roman, 'i' italic, 'sup'/'sub' at 70 %
_GEN = [('(', 'sup'), ('gen', 'sup i'), (')', 'sup')]
E_TITLES = {'3e1': [
    [([('Influence', '')], False), ([('(structural)', '')], False),
     ([('|', ''), ('P', 'i')] + _GEN + [('|', '')], True)],
    [([('Susceptibility', '')], False), ([('(structural)', '')], False),
     ([('|', ''), ('S', 'i')] + _GEN + [('|', '')], True)],
    [([('Dynamical', '')], False),
     ([('(signed, ', ''), ('J\u0303', 'i'), ('ss', 'sub i'), (') ', ''),
       ('\u03c6\u0304', 'i')], False),
     ([('[+ source / \u2212 sink]', '')], False)]]}
FONT_FILES = {'': '/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf',
              'i': '/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Oblique.ttf'}
E_TITLE_PT = 6.5
E_TITLE_SPACE_MM = 8.5            # room kept above the matrices for E_TITLES
# rotated x tick labels dropped (the panel below shows them)
YEO7 = r'^(Vis|SomMot|DorsAttn|SalVentAttn|Limbic|Cont|Default)$'
DROP_XTICKS = {'3e1'}               # a, c keep their x labels (2026-10-22)
for n in ('3a1', '3c1'):
    DROP_TEXT[n] += ['^Network B$']
# tspans cut out of a label (regex), leaving the rest of the label in place
TRIM_TSPAN = {}
# labels replaced by another string before layout, right-anchored at the end of the
# original so rotated tick labels stay pinned at their tick (2026-11-04: panel e uses
# the short network names of panels a-d; 3e1's x labels are dropped, see DROP_XTICKS)
SHORT_YEO7 = {'Vis': 'Vis', 'SomMot': 'SM', 'DorsAttn': 'DA', 'SalVentAttn': 'SVA',
              'Limbic': 'Lim', 'Cont': 'Cont', 'Default': 'Def'}
RENAME_TEXT = {'3e2': SHORT_YEO7}
# behaviour switches (other figures reusing this module override them)
THIN_CBAR = True               # numeric tick columns keep only their extremes (+ 0)
NUMERIC_LEFT = True            # numeric tick columns are colorbar ticks (left-aligned)
TITLE_MIN_PT = 7.5             # texts at least this big (and unaligned) are titles
# chord-diagram node names: always centred in their circle (otherwise names sharing a
# left/right edge are taken for a tick column and grow sideways, off-centre)
CHORD_PANELS = {'3a2', '3b2', '3c2', '3d2'}
NODE_LABELS = {'Vis', 'SM', 'DA', 'SVA', 'Lim', 'Cont', 'Def'}
EXTRA_PARTS = None             # optional f(place, boxes, panels) -> list of SVG strings
PARSER = etree.XMLParser(huge_tree=True, remove_blank_text=False)


# target final font sizes (pt); raised 2026-11-04 (were 5.0 / 6.5 / 5.0 / 5.0 / 5.5)
FONT_PT = {
    'e_ticks': 5.5,        # 3e1 / 3e2 ticks (titles are redrawn, E_TITLES)
    'title': 7.5,
    'node': 6.0,           # chord node labels, inside the circles
    'heat': 6.5,           # heatmap ticks, axis and colorbar labels
    'chord_cbar': 6.5,     # chord colorbar
}


def target_pt(name, orig_pt, align, s=''):
    if name.startswith('3e'):
        if s.strip() in SHORT_YEO7.values():
            return FONT_PT['heat']          # network names: as in panels a-d
        return FONT_PT['e_ticks']
    if align == 'title':
        return FONT_PT['title']
    if name.endswith('2') and align == 'c':
        return FONT_PT['node']
    if name.endswith('1'):
        return FONT_PT['heat']
    return FONT_PT['chord_cbar']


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


def box_gap(a, b):
    """Distance between two boxes (x0 y0 x1 y1); 0 when they overlap."""
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return np.hypot(dx, dy)


# ---------------------------------------------------------------- panel prep
def font_size(text_el):
    return max(float(x) for x in
               re.findall(r'font-size:([\d.]+)px', etree.tostring(text_el).decode()))


def is_glyph(path_el):
    """Mathtext glyph outline: unstroked fill drawn in font units (tiny scale)."""
    if 'stroke:none' not in (path_el.get('style') or ''):
        return False
    M = parse_transform(path_el.get('transform'))
    return np.hypot(M[0, 0], M[1, 0]) < 0.1


def move(el, M):
    """Apply M (given in document coordinates) to an element."""
    C = parent_ctm(el)
    el.set('transform', fmt_matrix(np.linalg.inv(C) @ M @ C @ parse_transform(el.get('transform'))))


def fit_colorbars(root, bb, texts, owner):
    """Squeeze each colorbar (bar, outline, tick marks, tick labels) vertically onto the
    height of the matrix to its left; bb is updated in place."""
    imgs = [el for el in root.iter(f'{{{SVG_NS}}}image') if el.get('id') in bb]
    w = {el: bb[el.get('id')][2] for el in imgs}
    mats = [el for el in imgs if w[el] >= 0.5 * max(w.values())]
    for bar in (el for el in imgs if el not in mats):
        bx, by, bw, bh = bb[bar.get('id')]
        left = [m for m in mats if bb[m.get('id')][0] < bx]
        mx, my, mw, mh = bb[max(left, key=lambda m: bb[m.get('id')][0]).get('id')]
        sc = mh / bh
        M = np.array([[1, 0, 0], [0, sc, my - by * sc], [0, 0, 1]])

        def inside(i, x_hi):
            x, y, ww, hh = bb[i]
            return x >= bx - 2 and x + ww <= x_hi and y >= by - 2 and y + hh <= by + bh + 2
        for el in [bar] + [q for q in root.iter(f'{{{SVG_NS}}}path')
                           if q.get('id') in bb and not is_glyph(q)
                           and inside(q.get('id'), bx + bw + 10)]:
            move(el, M)
            x, y, ww, hh = bb[el.get('id')]
            bb[el.get('id')] = (x, my + (y - by) * sc, ww, hh * sc)
        for i, t in enumerate(texts):
            x, y, ww, hh = bb[t.get('id')]
            cy = y + hh / 2
            if not (bx + bw <= x <= bx + bw + 30 and by - 2 <= cy <= by + bh + 2):
                continue
            dy = my + (cy - by) * sc - cy
            T = np.array([[1, 0, 0], [0, 1, dy], [0, 0, 1]])
            for el in [t] + owner.get(i, []):
                move(el, T)
                x, y, ww, hh = bb[el.get('id')]
                bb[el.get('id')] = (x, y + dy, ww, hh)


def matrix_boxes(root, bb):
    """Heatmap images (wide ones; colorbars are narrow), left to right."""
    imgs = [bb[el.get('id')] for el in root.iter(f'{{{SVG_NS}}}image') if el.get('id') in bb]
    if not imgs:
        return []
    wmax = max(b[2] for b in imgs)
    return sorted((np.array([x, y, x + w, y + h]) for x, y, w, h in imgs if w >= 0.5 * wmax),
                  key=lambda b: b[0])


def align_subplots(root, bb, targets):
    """Shift each subplot (everything before the next matrix starts) so that its matrix
    starts at targets[k]."""
    mats = matrix_boxes(root, bb)
    edges = [m[0] for m in mats[1:]] + [np.inf]
    for el in list(root.iter(f'{{{SVG_NS}}}path', f'{{{SVG_NS}}}image', f'{{{SVG_NS}}}text')):
        i = el.get('id')
        if i not in bb or any(a.tag in (f'{{{SVG_NS}}}clipPath', f'{{{SVG_NS}}}defs')
                              for a in el.iterancestors()):
            continue
        x, y, w, h = bb[i]
        # texts by their right end (rotated ticks end at their tick); drawing by its left
        # end, with a margin catching the next matrix's left spine and y tick marks
        if el.tag == f'{{{SVG_NS}}}text':
            k = next(j for j, e in enumerate(edges) if x + w <= e + 1)
        else:
            k = next(j for j, e in enumerate(edges) if x < e - 6)
        dx = targets[k] - mats[k][0]
        move(el, np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1]]))
        bb[i] = (x + dx, y, w, h)


def rename_texts(root, mapping):
    """Replace single-tspan labels by mapping[label], keeping their end point: the new
    string is right-anchored where the original string ended (advance width measured
    with the DejaVu Sans metrics, plus the tspan's kerning dx)."""
    from PIL import ImageFont
    font = ImageFont.truetype(FONT_FILES[''], 1000)
    for t in root.iter(f'{{{SVG_NS}}}text'):
        spans = list(t.iter(f'{{{SVG_NS}}}tspan'))
        old = ''.join(t.itertext()).strip()
        if len(spans) != 1 or old not in mapping or mapping[old] == old:
            continue
        sp = spans[0]
        fs = float(re.search(r'font-size:([\d.]+)px', sp.get('style')).group(1))
        dx = sum(float(v) for v in (sp.get('dx') or '0').split())
        end = float(sp.get('x', '0')) + font.getlength(old) / 1000 * fs + dx
        sp.text = mapping[old]
        sp.set('x', f'{end:.4f}')
        sp.attrib.pop('dx', None)
        sp.set('style', sp.get('style') + ';text-anchor:end')


class Panel:
    def __init__(self, name, svg_path, ref=None):
        self.name = name
        self.tree = etree.parse(str(svg_path), PARSER)
        root = self.tree.getroot()
        if name in TRIM_TSPAN:
            for sp in list(root.iter(f'{{{SVG_NS}}}tspan')):
                if any(re.search(m, sp.text or '') for m in TRIM_TSPAN[name]):
                    sp.getparent().remove(sp)
            svg_path = Path(tempfile.mkdtemp()) / svg_path.name
            self.tree.write(str(svg_path))
        if name in RENAME_TEXT:
            rename_texts(root, RENAME_TEXT[name])
            svg_path = Path(tempfile.mkdtemp()) / svg_path.name
            self.tree.write(str(svg_path))
        bb = query_bboxes(svg_path)

        def box(el):
            x, y, w, h = bb[el.get('id')]
            return np.array([x, y, x + w, y + h])

        texts = list(root.iter(f'{{{SVG_NS}}}text'))
        glyphs = [p for p in root.iter(f'{{{SVG_NS}}}path')
                  if p.get('id') in bb and is_glyph(p)]
        owner, loose = {}, []
        for g in glyphs:
            gb = box(g)
            dist = [box_gap(gb, box(t)) for t in texts]
            i = int(np.argmin(dist))
            fs = font_size(texts[i]) * 1.4
            if dist[i] < fs:
                owner.setdefault(i, []).append(g)
            else:
                loose.append(g)
        if name in FIT_CBAR:
            fit_colorbars(root, bb, texts, owner)
        if ref is not None:
            align_subplots(root, bb, [m[0] for m in ref.mats])
        elif name in SPREAD_PX:
            align_subplots(root, bb, [m[0] + k * SPREAD_PX[name]
                                      for k, m in enumerate(matrix_boxes(root, bb))])

        self.texts = []
        for i, t in enumerate(texts):
            s = ''.join(t.itertext())
            gl = owner.get(i, [])
            M = parse_transform(t.get('transform'))
            ang = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
            xtick = name in DROP_XTICKS and abs(abs(ang) - 45) < 2 and re.match(YEO7, s.strip())
            if xtick or any(re.search(m, s.strip()) for m in DROP_TEXT.get(name, [])):
                for el in [t] + gl:
                    el.getparent().remove(el)
                # mathtext rules (overbars) are stroked lines: drop thin paths
                # lying within one font height of the dropped text
                tb = box(t) + np.array([-1, -1, 1, 0]) * font_size(t) * 1.4
                for q in list(root.iter(f'{{{SVG_NS}}}path')):
                    if q.get('id') in bb and not is_glyph(q):
                        qb = box(q)
                        if (qb[3] - qb[1] < 3 and qb[0] >= tb[0] and qb[2] <= tb[2]
                                and qb[1] >= tb[1] and qb[3] <= tb[3]):
                            q.getparent().remove(q)
                continue
            b = box(t)
            for g in gl:
                gb = box(g)
                b = np.r_[np.minimum(b[:2], gb[:2]), np.maximum(b[2:], gb[2:])]
            ctm = parent_ctm(t) @ M
            fs_pt = font_size(t) * np.hypot(ctm[0, 0], ctm[1, 0]) * 0.75
            self.texts.append(dict(
                els=[(el, el.get('transform') or '') for el in [t] + gl],
                box=b, ang=ang, fs=fs_pt, s=s))
        self._glyph_titles(loose, box)
        if THIN_CBAR:
            self._thin_cbar_ticks()
        self.mats = matrix_boxes(root, bb)
        self.page = self._content_box(root, bb)
        self._classify()

    def _glyph_titles(self, glyphs, box):
        """Mathtext set with no plain text nearby (e.g. a title that is only a formula)
        comes out as loose glyph paths: cluster them and scale each cluster as a title."""
        clusters = []
        for g in glyphs:
            gb = box(g)
            near = [c for c in clusters if box_gap(gb, c['box']) < 6]
            c = {'els': [g], 'box': gb}
            for o in near:
                clusters.remove(o)
                c['els'] += o['els']
                c['box'] = np.r_[np.minimum(c['box'][:2], o['box'][:2]),
                                 np.maximum(c['box'][2:], o['box'][2:])]
            clusters.append(c)
        for c in clusters:
            h_pt = (c['box'][3] - c['box'][1]) * 0.75
            self.texts.append(dict(els=[(el, el.get('transform') or '') for el in c['els']],
                                   box=c['box'], ang=0.0, fs=h_pt / 1.3, s='<formula>',
                                   force='title'))

    def _thin_cbar_ticks(self):
        """Keep the lowest and highest label of each colorbar column, and 0 when the
        scale is diverging."""
        num = [d for d in self.texts if abs(d['ang']) < 1
               and re.fullmatch(r'[\d.]+', d['s'].strip())]
        cols = []
        for d in num:
            col = next((c for c in cols if abs(c[0]['box'][0] - d['box'][0]) < 3), None)
            (col.append(d) if col else cols.append([d]))
        for col in cols:
            col.sort(key=lambda d: d['box'][1])
            for d in col[1:-1]:
                if float(d['s']) == 0:
                    continue
                for el, _ in d['els']:
                    el.getparent().remove(el)
                self.texts.remove(d)

    def _content_box(self, root, bb):
        """Bounding box of everything drawn; the page-sized figure background patch is
        removed (with overflow visible it would paint over the neighbouring panels)."""
        vb = [float(x) for x in root.get('viewBox').split()]
        page_w, page_h = vb[2], vb[3]
        box = None
        for el in list(root.iter(f'{{{SVG_NS}}}path', f'{{{SVG_NS}}}image', f'{{{SVG_NS}}}text')):
            i = el.get('id')
            if i not in bb or any(a.tag in (f'{{{SVG_NS}}}clipPath', f'{{{SVG_NS}}}defs')
                                  for a in el.iterancestors()):
                continue
            x, y, w, h = bb[i]
            if w > 0.95 * page_w and h > 0.95 * page_h:
                el.getparent().remove(el)
                continue
            b = np.array([x, y, x + w, y + h])
            box = b if box is None else np.r_[np.minimum(box[:2], b[:2]),
                                               np.maximum(box[2:], b[2:])]
        return box + np.array([-1, -1, 1, 1]) * CROP_PAD_PX

    def _classify(self):
        horiz = [d for d in self.texts if abs(d['ang']) < 1]
        tol = 0.8
        for d in self.texts:
            x0, y0, x1, y1 = d['box']
            d['ax'] = None
            if abs(abs(d['ang']) - 45) < 2:
                d['align'] = 'tr'                      # rotated tick: pinned at tick end
                continue
            if abs(abs(d['ang']) - 90) < 2:
                d['align'] = 'vlabel'
                continue
            same_r = [o for o in horiz if o is not d and abs(o['box'][2] - x1) < tol]
            same_l = [o for o in horiz if o is not d and abs(o['box'][0] - x0) < tol]
            numeric = re.fullmatch(r'[\d.]+', d['s'].strip()) is not None
            if d.get('force'):
                d['align'] = d['force']
            elif self.name in CHORD_PANELS and d['s'].strip() in NODE_LABELS:
                d['align'] = 'c'                   # node name: grow about the circle centre
            elif NUMERIC_LEFT and numeric and (same_r or same_l):
                # colorbar ticks: matplotlib left-aligns them next to the bar; grow
                # away from the bar, from the column's left edge (minus glyphs included)
                d['align'] = 'l'
                d['ax'] = min(o['box'][0] for o in same_r + same_l + [d])
            elif same_r and same_l:
                # a tick column of equal right edges; colorbar columns (right half)
                # grow away from the bar, from the column's left edge
                mid = (self.page[0] + self.page[2]) / 2
                if x1 < mid:
                    d['align'] = 'r'
                else:
                    d['align'] = 'l'
                    d['ax'] = min(o['box'][0] for o in same_r + same_l + [d])
            elif same_r:
                d['align'] = 'r'
                if x1 > (self.page[0] + self.page[2]) / 2:
                    d['align'] = 'l'               # colorbar ticks with minus glyphs
                    d['ax'] = min(o['box'][0] for o in same_r + [d])
            elif same_l:
                d['align'] = 'l'
            else:
                big = 15 if self.name.startswith('3e') else TITLE_MIN_PT
                d['align'] = 'title' if d['fs'] >= big else 'c'

    def enlarge(self, scale_pt_per_px):
        """Set text transforms for a panel drawn at scale_pt_per_px; return content bbox."""
        avail_w = self.page[2] - self.page[0]
        for d in self.texts:
            x0, y0, x1, y1 = d['box']
            tgt = target_pt(self.name, d['fs'], d['align'], d['s'])
            k = max(1.0, tgt / (d['fs'] * scale_pt_per_px / 0.75))
            if d['align'] == 'title':                     # keep inside panel width
                k = max(1.0, min(k, 0.98 * avail_w / (x1 - x0)))
            if d['align'] == 'vlabel':                    # keep inside panel height
                room = 2 * min((y0 + y1) / 2 - self.page[1], self.page[3] - (y0 + y1) / 2)
                k = max(1.0, min(k, 0.97 * room / (y1 - y0)))
            cy = (y0 + y1) / 2
            above = ((x0 + x1) / 2, y1 + 0.3 * (y1 - y0))  # grows upward, clear of lines below
            P = {'r': (x1, cy), 'l': (d['ax'] if d['ax'] is not None else x0, cy),
                 'c': ((x0 + x1) / 2, cy), 'title': above,
                 'tr': (x1, y0), 'vlabel': ((x0 + x1) / 2, cy)}[d['align']]
            d['k'], d['P'] = k, np.array(P)
            d['new'] = np.array([P[0] + (x0 - P[0]) * k, P[1] + (y0 - P[1]) * k,
                                 P[0] + (x1 - P[0]) * k, P[1] + (y1 - P[1]) * k])
            d['shift'] = np.zeros(2)
        self._push_vlabels()
        self._push_xlabels()
        box = self.page.copy()
        for d in self.texts:
            nb = d['new'] + np.r_[d['shift'], d['shift']]
            box[:2] = np.minimum(box[:2], nb[:2]); box[2:] = np.maximum(box[2:], nb[2:])
            M = (np.array([[1, 0, d['shift'][0]], [0, 1, d['shift'][1]], [0, 0, 1]]) @
                 np.array([[1, 0, d['P'][0]], [0, 1, d['P'][1]], [0, 0, 1]]) @
                 np.diag([d['k'], d['k'], 1]) @
                 np.array([[1, 0, -d['P'][0]], [0, 1, -d['P'][1]], [0, 0, 1]]))
            for el, orig_tf in d['els']:
                C = parent_ctm(el)
                L = np.linalg.inv(C) @ M @ C            # same move in parent coords
                el.set('transform', fmt_matrix(L @ parse_transform(orig_tf)))
        return box

    def _push_vlabels(self):
        """Keep the original gap between a vertical axis label and its tick-label column."""
        horiz = [d for d in self.texts if d['align'] in ('r', 'l')]
        for v in (d for d in self.texts if d['align'] == 'vlabel'):
            vx0, vy0, vx1, vy1 = v['box']
            near = [d for d in horiz                         # the adjacent tick column
                    if min(abs(d['box'][0] - vx1), abs(vx0 - d['box'][2])) < 40
                    and d['box'][1] < vy1 and d['box'][3] > vy0]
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

    def _push_xlabels(self):
        """Keep the original gap between an x axis label and the rotated ticks above it."""
        ticks = [d for d in self.texts if d['align'] == 'tr']
        for v in (d for d in self.texts if d['align'] == 'c' and abs(d['ang']) < 1):
            vx0, vy0, vx1, vy1 = v['box']
            above = [d for d in ticks if d['box'][3] <= vy0 + 1 and vy0 - d['box'][3] < 30
                     and d['box'][0] < vx1 and d['box'][2] > vx0]
            if not above:
                continue
            gap = (vy0 - max(d['box'][3] for d in above)) * v['k']
            edge = max(d['new'][3] for d in above)
            v['shift'][1] = (edge + gap) - v['new'][1]

    def as_group_string(self, prefix):
        root = self.tree.getroot()
        s = ''.join(etree.tostring(c).decode() for c in root)
        s = re.sub(r'\sxmlns(:\w+)?="[^"]*"', '', s)
        s = re.sub(r'\bid="([^"]+)"', lambda m: f'id="{prefix}{m.group(1)}"', s)
        s = re.sub(r'url\(#([^)]+)\)', lambda m: f'url(#{prefix}{m.group(1)})', s)
        s = re.sub(r'href="#([^"]+)"', lambda m: f'href="#{prefix}{m.group(1)}"', s)
        return s


# ---------------------------------------------------------------- layout
def share_x(boxes):
    for group in SHARE_X:
        for i in (0, 2):
            f = min if i < 2 else max
            v = f(boxes[n][i] for n in group)
            for n in group:
                boxes[n][i] = v


def title_line(segs, cx, base, fs, overline):
    """SVG for one title line centred at cx; the overline is drawn as a rule over the
    measured line width (text-decoration breaks at the superscript)."""
    from PIL import ImageFont
    spans, width = [], 0.0
    for txt, kind in segs:
        small = 'sup' in kind or 'sub' in kind
        f = fs * (0.7 if small else 1.0)
        font = ImageFont.truetype(FONT_FILES['i' if 'i' in kind.split() else ''], 1000)
        width += font.getlength(txt) / 1000 * f
        st = 'font-style:italic;' if 'i' in kind.split() else ''
        if small:
            st += f'font-size:{f:.4f}px;baseline-shift:{"super" if "sup" in kind else "sub"};'
        spans.append(f'<tspan style="{st}">{txt}</tspan>' if st else txt)
    x0 = cx - width / 2
    out = (f'<text x="{x0:.3f}" y="{base:.3f}" xml:space="preserve" '
           f'style="font-family:\'DejaVu Sans\',Arial,sans-serif;font-size:{fs:.4f}px">'
           + ''.join(spans) + '</text>')
    if overline:
        yo = base - 1.0 * fs
        out += (f'<line x1="{x0:.3f}" x2="{x0 + width:.3f}" y1="{yo:.3f}" y2="{yo:.3f}" '
                f'stroke="#000" stroke-width="{0.06 * fs:.4f}"/>')
    return out


def mat_w(panel):
    return panel.mats[0][2] - panel.mats[0][0]


def row_geometry(i, row, geo, boxes, panels):
    """x, width, height (mm) of each panel of a row, or None while a reference is unplaced."""
    bw = {n: boxes[n][2] - boxes[n][0] for n in row}
    bh = {n: boxes[n][3] - boxes[n][1] for n in row}
    out = {}
    for n in row:
        if n in SAME_SCALE or n in MATCH_MATRIX:
            r = SAME_SCALE.get(n) or MATCH_MATRIX[n]
            if r not in geo:
                return None
            mm_px = geo[r][1] / (boxes[r][2] - boxes[r][0])
            if n in MATCH_MATRIX:
                mm_px *= mat_w(panels[r]) / mat_w(panels[n])
            if len(row) == 1:                            # keep inside the page width
                mm_px = min(mm_px, (FIG_W_MM - LABEL_W_MM) / bw[n])
            x = geo[r][0] if len(row) > 1 else max(LABEL_W_MM, (FIG_W_MM - mm_px * bw[n]) / 2)
            out[n] = (x, mm_px * bw[n], mm_px * bh[n])
    if out:
        return out
    row_w = ROW_W_MM.get(i, FIG_W_MM)
    gaps = [PAIR_GAP_MM if j == 2 else GAP_MM for j in range(1, len(row))]
    f = [REL_H.get(n, 1.0) for n in row]
    ar = [bw[n] / bh[n] for n in row]
    h = (row_w - sum(gaps) - LABEL_W_MM * len(row)) / sum(a * fi for a, fi in zip(ar, f))
    x = (FIG_W_MM - row_w) / 2
    for j, (n, a, fi) in enumerate(zip(row, ar, f)):
        out[n] = (x + LABEL_W_MM, a * h * fi, h * fi)
        x += LABEL_W_MM + a * h * fi + (gaps[j] if j < len(gaps) else 0)
    return out


def layout(panels):
    boxes = {n: p.page.copy() for n, p in panels.items()}
    share_x(boxes)
    for _ in range(12):                                  # fixed point: scale <-> bbox
        geo, todo = {}, list(enumerate(ROWS))
        while todo:                                      # rows whose references are placed
            for i, row in list(todo):
                g = row_geometry(i, row, geo, boxes, panels)
                if g is not None:
                    geo.update(g)
                    todo.remove((i, row))
        place = {}
        y = TOP_PAD_MM
        for row in ROWS:
            if any(n in pair for pair in PAIR_TITLES for n in row):
                y += HEADER_MM
            hmax = max(geo[n][2] for n in row)
            for n in row:                                # top-aligned; REL_H panels centred
                x, w, h = geo[n]
                place[n] = (x, y + ((hmax - h) / 2 if n in REL_H else 0), w, h)
            y += hmax + ROW_GAP_MM
        new = {}
        for n, p in panels.items():
            pt_per_px = place[n][2] * PT_PER_MM / (boxes[n][2] - boxes[n][0])
            new[n] = p.enlarge(pt_per_px)
            if n in E_TITLES:                            # room for the redrawn titles
                need = E_TITLE_SPACE_MM * (boxes[n][2] - boxes[n][0]) / place[n][2]
                new[n][1] = min(new[n][1], min(m[1] for m in p.mats) - need)
        share_x(new)
        if all(np.allclose(new[n], boxes[n], atol=0.05) for n in panels):
            break
        boxes = new
    return place, boxes, y - ROW_GAP_MM


def use_vertical_layout():
    """Single-column variant: one heatmap + chord pair per row, x ticks on d1 only."""
    global FIG_W_MM, ROWS, ROW_W_MM, SHARE_X, SAME_SCALE, PAIR_TITLES, DROP_XTICKS, SPREAD_PX
    FIG_W_MM = 89.0
    ROWS = [('3a1', '3a2'), ('3b1', '3b2'), ('3c1', '3c2'), ('3d1', '3d2'), ('3e1',), ('3e2',)]
    ROW_W_MM = {}
    PAIR_TITLES = {('3a1', '3a2'): 'REST1 (HCP)', ('3b1', '3b2'): 'SOCIAL (HCP)',
                   ('3c1', '3c2'): 'W (sleep)', ('3d1', '3d2'): 'N3 (sleep)'}
    SHARE_X = [('3e1', '3e2'), ('3a1', '3b1', '3c1', '3d1'), ('3a2', '3b2', '3c2', '3d2')]
    SAME_SCALE = {'3e2': '3e1'}
    for n in ('3a1', '3b1', '3c1'):
        SAME_SCALE[n], SAME_SCALE[n[:2] + '2'] = '3d1', '3d2'
    DROP_XTICKS = {'3a1', '3b1', '3c1', '3e1'}
    for n in ('3a1', '3b1', '3c1'):
        if '^Network B$' not in DROP_TEXT[n]:
            DROP_TEXT[n].append('^Network B$')
    SPREAD_PX = {'3e1': 40.0}


def main(svg_dir, out, variant='grid'):
    if variant == 'vertical':
        use_vertical_layout()
    svg_dir = Path(svg_dir)
    panels = {}
    for n in PANELS:
        panels[n] = Panel(n, svg_dir / f'{n}.svg', panels.get(ALIGN_TO.get(n)))
    place, boxes, H = layout(panels)
    parts = []
    for n in PANELS:
        x, y, w, h = place[n]
        b = boxes[n]
        parts.append(
            f'<svg x="{x:.4f}" y="{y:.4f}" width="{w:.4f}" height="{h:.4f}" '
            f'viewBox="{b[0]:.3f} {b[1]:.3f} {b[2]-b[0]:.3f} {b[3]-b[1]:.3f}" '
            f'overflow="visible" id="panel_{n[1:]}">{panels[n].as_group_string(n[1:] + "_")}</svg>')
        pair = next((p for p in PAIR_TITLES if p[0] == n), None)
        if pair:
            x1 = place[pair[1]][0] + place[pair[1]][2]
            parts.append(
                f'<text x="{(x - LABEL_W_MM + x1) / 2:.3f}" '
                f'y="{y - HEADER_MM + 0.75 * COL_TITLE_PT / PT_PER_MM:.3f}" '
                f'text-anchor="middle" style="font-family:\'DejaVu Sans\',Arial,sans-serif;'
                f'font-weight:bold;font-size:{COL_TITLE_PT / PT_PER_MM:.4f}px" '
                f'id="pairtitle_{n[1:]}">{escape(PAIR_TITLES[pair])}</text>')
        sx, sy = w / (b[2] - b[0]), h / (b[3] - b[1])
        fs = E_TITLE_PT / PT_PER_MM
        for m, lines in zip(panels[n].mats, E_TITLES.get(n, [])):
            cx = x + ((m[0] + m[2]) / 2 - b[0]) * sx
            base = y + (m[1] - b[1]) * sy - 0.35 * fs
            yb = base
            for segs, over in reversed(lines):
                parts.append(title_line(segs, cx, yb, fs, over))
                yb -= (1.45 if over else 1.25) * fs     # clear the overline
        if LABELS[n]:
            parts.append(
                f'<text x="{x - LABEL_W_MM:.3f}" y="{y + LABEL_PT / PT_PER_MM * 0.8:.3f}" '
                f'style="font-family:\'DejaVu Sans\',Arial,sans-serif;font-weight:bold;'
                f'font-size:{LABEL_PT / PT_PER_MM:.4f}px" id="label_{n[1:]}">{LABELS[n]}</text>')
    if EXTRA_PARTS:
        parts += EXTRA_PARTS(place, boxes, panels)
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
