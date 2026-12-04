#!/usr/bin/env python3
import matplotlib.pyplot as plt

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
    },
}


def apply_plot_config(mode: str = 'paper') -> int:
    """Apply matplotlib style presets. Returns PLOT_DPI."""
    _p = _PRESETS[mode]

    if mode == 'paper':
        plt.style.use('seaborn-v0_8-paper')
    elif mode == 'presentation':
        plt.style.use('seaborn-v0_8-talk')

    plt.rcParams.update({
        'mathtext.fontset'      : _p['mathtext_fontset'],
        'font.family'           : _p['font_family'],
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
    print(f'  DPI           : {_p["figure_dpi"]}')
    print(f'  Font size     : {_p["font_size"]}')
    print(f'  Label size    : {_p["axes_labelsize"]}')
    print(f'  Title size    : {_p["title_fontsize"]}')
    print(f'  Legend size   : {_p["legend_fontsize"]}')
    print(f'  Line width    : {_p["lines_linewidth"]}')

    return _p['figure_dpi']
