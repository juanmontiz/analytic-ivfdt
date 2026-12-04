import matplotlib.pyplot as plt

# Max print width per preset, in mm (None = no journal-specified limit).
# Not an rcParam -- matplotlib figsize is set per-figure; use mm_to_inches()
# below to size a figure's `figsize` against this limit.
MAX_FIG_WIDTH_MM = {
    'paper': None,
    'presentation': None,
    'nature': 180,
}


def mm_to_inches(mm: float) -> float:
    """Convert a millimetre width (e.g. a journal's max figure width) to inches."""
    return mm / 25.4


_PRESETS = {
    'paper': {
        'font_family'      : 'serif',
        'font_serif'       : ['Computer Modern Roman', 'DejaVu Serif', 'Times New Roman'],
        'font_sans_serif'  : ['Arial', 'Helvetica', 'DejaVu Sans'],
        'mathtext_fontset' : 'cm',
        'font_size'        : 8,
        'title_fontsize'   : 10,
        'axes_labelsize'   : 9,
        'axes_titlesize'   : 10,
        'xtick_labelsize'  : 8,
        'ytick_labelsize'  : 8,
        'legend_fontsize'  : 7,
        'lines_linewidth'  : 0.8,
        'axes_linewidth'   : 0.6,
        'figure_dpi'       : 300,
        'font_scale'       : 0.9,
    },
    'presentation': {
        'font_family'      : 'sans-serif',
        'font_serif'       : ['Computer Modern Roman', 'DejaVu Serif', 'Times New Roman'],
        'font_sans_serif'  : ['Arial', 'Helvetica', 'DejaVu Sans'],
        'mathtext_fontset' : 'dejavusans',
        'font_size'        : 16,
        'title_fontsize'   : 18,
        'axes_labelsize'   : 17,
        'axes_titlesize'   : 18,
        'xtick_labelsize'  : 14,
        'ytick_labelsize'  : 14,
        'legend_fontsize'  : 13,
        'lines_linewidth'  : 2.0,
        'axes_linewidth'   : 1.5,
        'figure_dpi'       : 150,
        'font_scale'       : 1.6,
    },
    # Springer-Nature general artwork guideline (applies to Nature Physics
    # and sibling journals): min. 300 dpi, max. 180 mm width (MAX_FIG_WIDTH_MM
    # above), 5-7 pt sans-serif labelling, Greek via a sans-serif math font
    # (matplotlib has no literal "Symbol" font; 'dejavusans' is the closest
    # sans-serif substitute so Greek matches the Latin label face).
    #
    # NOT enforceable via rcParams -- check by hand when building figures in
    # this mode: use scale bars, not magnification factors; include error
    # bars where appropriate; never flatten labels/scale/error bars onto a
    # raster image (keep them as separate, editable vector elements) --
    # per the guideline, uneditable or low-resolution images are one of the
    # most common reasons for manuscript-preparation delay.
    'nature': {
        'font_family'      : 'sans-serif',
        'font_serif'       : ['Computer Modern Roman', 'DejaVu Serif', 'Times New Roman'],
        'font_sans_serif'  : ['Arial', 'Helvetica', 'DejaVu Sans'],
        'mathtext_fontset' : 'dejavusans',
        'font_size'        : 7,
        'title_fontsize'   : 7,
        'axes_labelsize'   : 7,
        'axes_titlesize'   : 7,
        'xtick_labelsize'  : 6,
        'ytick_labelsize'  : 6,
        'legend_fontsize'  : 5.5,
        'lines_linewidth'  : 0.8,
        'axes_linewidth'   : 0.6,
        'figure_dpi'       : 300,
        'font_scale'       : 0.7,
    },
}


def apply_plot_config(mode: str = 'paper', font_family: str | None = None) -> tuple[int, float]:
    """Apply matplotlib style presets. Returns (PLOT_DPI, FONT_SCALE).

    font_family: optional override, 'serif' or 'sans-serif' -- lets a
    preset's sizes/dpi/width be reused with the other font family (e.g. a
    journal in the 'nature'-sized family that wants serif instead of
    sans-serif) without duplicating the whole preset.
    """
    _p = _PRESETS[mode]
    _family = font_family if font_family is not None else _p['font_family']

    if mode == 'paper':
        plt.style.use('seaborn-v0_8-paper')
    elif mode == 'presentation':
        plt.style.use('seaborn-v0_8-talk')
    elif mode == 'nature':
        plt.style.use('seaborn-v0_8-paper')

    plt.rcParams.update({
        'mathtext.fontset'      : _p['mathtext_fontset'],
        'font.family'           : _family,
        'font.serif'            : _p['font_serif'],
        'font.sans-serif'       : _p['font_sans_serif'],
        'font.size'             : _p['font_size'],
        'axes.labelsize'        : _p['axes_labelsize'],
        'axes.titlesize'        : _p['axes_titlesize'],
        'xtick.labelsize'       : _p['xtick_labelsize'],
        'ytick.labelsize'       : _p['ytick_labelsize'],
        'legend.fontsize'       : _p['legend_fontsize'],
        'lines.linewidth'       : _p['lines_linewidth'],
        'axes.linewidth'        : _p['axes_linewidth'],
        'figure.dpi'            : _p['figure_dpi'],
        'savefig.dpi'           : _p['figure_dpi'],
        'axes.spines.top'       : True,
        'axes.spines.right'     : True,
        'animation.embed_limit' : 50,
    })

    print(f'Plot mode : {mode}')
    print(f'  Font family   : {_family}' + (' (override)' if font_family is not None else ''))
    print(f'  Font size     : {_p["font_size"]}')
    print(f'  Label size    : {_p["axes_labelsize"]}')
    print(f'  Title size    : {_p["title_fontsize"]}')
    print(f'  Legend size   : {_p["legend_fontsize"]}')
    print(f'  Line width    : {_p["lines_linewidth"]}')
    print(f'  DPI           : {_p["figure_dpi"]}')
    print(f'  Font scale    : {_p["font_scale"]}')    

    return _p['figure_dpi'], _p['font_scale']
