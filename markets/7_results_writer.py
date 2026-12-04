#!/usr/bin/env python3
"""
Results Writer Module — Save IV-FDT Analysis Results to Markdown Files

This module provides functions to write comprehensive analysis results to 
well-organized markdown files for easy interpretation and navigation.

Author: IV-FDT Pipeline
"""

import numpy as np
import os
from datetime import datetime


def write_window_validation_summary(validation_records, node_names, window_labels, output_dir, prefix=""):
    """Write chronological held-out validation metrics for sliding windows."""
    filepath = os.path.join(output_dir, f'{prefix}heldout_validation_summary.md')

    def numeric(record, key):
        try:
            return float(record.get(key, np.nan))
        except (AttributeError, TypeError, ValueError, OverflowError):
            return np.nan

    def metric(record, key):
        value = numeric(record, key)
        return f'{value:.4g}' if np.isfinite(value) else 'N/A'

    def text(record, key, default='unavailable'):
        value = record.get(key, default) if isinstance(record, dict) else default
        return str(value) if value is not None else default

    records = validation_records if isinstance(validation_records, dict) else {}
    labels = list(window_labels)

    def record_for(label):
        record = records.get(label)
        return record if isinstance(record, dict) else {}

    unavailable = {
        'validation': 0,
        'nll': 0,
        'stability': 0,
        'preprocessing': 0,
    }
    for label in labels:
        record = record_for(label)
        if text(record, 'status') != 'ok':
            unavailable['validation'] += 1
        if not np.isfinite(numeric(record, 'ou_one_step_nll')):
            unavailable['nll'] += 1
        if text(record, 'stability_status') == 'unavailable':
            unavailable['stability'] += 1
        if text(record, 'preprocessing_status', 'ok') not in ('ok', 'causal_train_fitted_v1'):
            unavailable['preprocessing'] += 1

    with open(filepath, 'w') as f:
        f.write('# Held-Out Window Validation Summary\n\n')
        f.write(f'**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n\n')
        f.write('Chronological 80/20 heldout evaluation. Each OU fit uses training rows only. '
                'Legacy composite goodness-of-fit remains in-sample and is not a heldout metric.\n\n')
        f.write(f'**Nodes ({len(node_names)}):** {", ".join(node_names)}\n\n')
        f.write('## One-Step Heldout Metrics\n\n')
        f.write('| Window | OU NLL | OU RMSE | Persistence RMSE | Train-mean RMSE | OU R2 | Persistence R2 | Train-mean R2 | Skill vs persistence | Skill vs train mean | Status | Preprocessing | Stability |\n')
        f.write('|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|\n')
        for label in labels:
            record = record_for(label)
            f.write(
                f'| {label} | {metric(record, "ou_one_step_nll")} | '
                f'{metric(record, "rmse")} | {metric(record, "persistence_rmse")} | '
                f'{metric(record, "train_mean_baseline_rmse")} | {metric(record, "r2_global")} | '
                f'{metric(record, "persistence_r2_global")} | {metric(record, "train_mean_baseline_r2_global")} | '
                f'{metric(record, "ou_skill_vs_persistence")} | {metric(record, "ou_skill_vs_train_mean")} | '
                f'{text(record, "status")} | {text(record, "preprocessing_status", "ok")} | '
                f'{text(record, "stability_status")} |\n'
            )
        f.write('\n')
        f.write('NLL applies to OU innovation covariance only; deterministic baselines have no NLL.\n\n')
        f.write('## Availability\n\n')
        f.write(f'- Validation status not `ok`: {unavailable["validation"]}/{len(labels)}\n')
        f.write(f'- OU NLL unavailable: {unavailable["nll"]}/{len(labels)}\n')
        f.write(f'- Preprocessing unavailable: {unavailable["preprocessing"]}/{len(labels)}\n')
        f.write(f'- Stability unavailable: {unavailable["stability"]}/{len(labels)}\n\n')
        f.write('These heldout summaries compare recorded forecast errors only. They do not establish model correctness or predictive validity.\n')

    print(f'Heldout validation summary written to: {filepath}')


def write_window_analysis_summary(
    block_results, window_months, node_names, output_dir, 
    ou_method='mle', var_order=None, window_type='Sliding'):
    """
    Write summary of N-month window analysis.
    
    Parameters
    ----------
    block_results : dict
        Results from run_block_a2 or similar
    window_months : int
        Window length in months
    node_names : list
        Node names
    output_dir : str
        Output directory
    ou_method : str
        OU estimation method
    var_order : int or None
        VAR order if used
    window_type : str
        Window type description (e.g. 'Sliding', 'Contiguous')
    """
    filepath = os.path.join(output_dir, f'{window_months}_month_windows_summary.md')
    
    windows = block_results['windows']
    ou_results = block_results.get('ou_results') or {}
    diagnostics = block_results.get('diagnostics') or {}
    node_metrics_all = block_results.get('node_metrics') or {}
    has_gamma = any(isinstance(result, dict) and 'Gamma' in result
                    for result in ou_results.values())
    
    with open(filepath, 'w') as f:
        # Header
        f.write(f'# IV-FDT Analysis — {window_months}-month {window_type} Windows\n\n')
        f.write(f'**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n\n')
        f.write('---\n\n')
        
        # Configuration
        f.write('## 1. Analysis Configuration\n\n')
        method_str = f'VAR({var_order})' if var_order else ou_method
        f.write(f'- **Method:** {method_str}\n')
        f.write(f'- **Window length:** {window_months} months\n')
        f.write(f'- **Number of windows:** {len(windows)}\n')
        f.write(f'- **Windows:** {", ".join(windows)}\n')
        f.write(f'- **Number of nodes:** {len(node_names)}\n\n')
        
        # GOF Evolution
        f.write('## 2. Model Quality Evolution\n\n')
        f.write('| Window | GOF | Mean R² | Status |\n')
        f.write('|--------|-----|---------|--------|\n')
        
        for w in windows:
            diagnostic = diagnostics.get(w)
            if isinstance(diagnostic, dict) and 'gof' in diagnostic:
                gof = diagnostic['gof']
                if isinstance(gof, dict):
                    gof_composite = gof.get('gof', np.nan)
                    r2_arr = gof.get('r_squared')
                    r2_mean = float(np.mean(r2_arr)) if r2_arr is not None and hasattr(r2_arr, '__len__') and len(r2_arr) > 0 else np.nan
                else:
                    gof_composite = r2_mean = np.nan
                
                if isinstance(gof_composite, (int, float)) and not np.isnan(gof_composite):
                    status = '✓ Good' if gof_composite >= 0.55 else ('⚠ Acceptable' if gof_composite >= 0.40 else '✗ Poor')
                else:
                    status = '—'
                
                def _fmt(v, fmt_spec='.3f'):
                    if isinstance(v, (int, float)) and not np.isnan(v):
                        return f'{v:{fmt_spec}}'
                    return '—'
                
                f.write(f'| {w} | {_fmt(gof_composite)} | {_fmt(r2_mean)} | {status} |\n')
        f.write('\n')
        
        # Global Metrics Evolution
        f.write('## 3. Global Nonequilibrium Metrics Evolution\n\n')
        f.write('| Window | $I_{\\text{self}}^{\\text{RMS}}$ | $I_{\\text{cross}}^{\\text{RMS}}$ | '
               '$I_{\\text{total}}^{\\text{RMS}}$ | $I_{\\text{skew}}^{\\text{RMS}}$ | Ratio anti/sym |\n')
        f.write('|--------|------------------------|------------------------|------------------------|'
               '------------------------|----------------|\n')
        
        for w in windows:
            if w in ou_results:
                m = ou_results[w]['metrics']
                
                f.write(f'| {w} | {m["I_self_rms"]:.6e} | {m["I_cross_rms"]:.6e} | '
                       f'{m["I_total_rms"]:.6e} | {m["I_skew_rms"]:.6e} | '
                       f'{m["ratio_anti_sym"]:.3f} |\n')
        f.write('\n')
        
        # Node-Level Trends
        f.write('## 4. Node-Level Metrics Across Windows\n\n')
        
        for idx, node in enumerate(node_names, 1):
            f.write(f'### 4.{idx} {node}\n\n')
            f.write('| Window | $I_{\\text{total}}$ | $I_{\\text{self}}$ | $I_{\\text{cross}}$ | '
                   '$I_{\\text{skew}}$ | Perturbability | Net Outflow | R² |\n')
            f.write('|--------|---------------------|-------------------|---------------------|'
                   '-------------------|----------------|-------------|----|\n')
            
            for w in windows:
                if w in node_metrics_all and node in node_metrics_all[w]:
                    nm = node_metrics_all[w][node]
                    diag_w = diagnostics.get(w, {})
                    r2_data = diag_w.get('r_squared')
                    node_idx = node_names.index(node) if node in node_names else -1
                    if r2_data is not None and hasattr(r2_data, '__getitem__'):
                        try:
                            r2 = float(r2_data[node_idx]) if node_idx >= 0 else np.nan
                        except (IndexError, TypeError, ValueError):
                            r2 = np.nan
                    else:
                        r2 = np.nan
                    
                    f.write(f'| {w} | {nm["I_total"]:.4e} | {nm["I_self"]:.4e} | {nm["I_cross"]:.4e} | '
                           f'{nm["I_skew"]:.4e} | {nm["perturbability"]:.4e} | '
                           f'{nm["net_outflow"]:.4e} | {r2:.3f} |\n')
            f.write('\n')
        
        # Stationarity Evolution (if available)
        stationarity_all = block_results.get('stationarity', {})
        if stationarity_all:
            f.write('## 5. Stationarity Evolution\n\n')
            f.write('*Average stationarity score across nodes per window*\n\n')
            f.write('| Window | Mean Score | Min Score | Max Score |\n')
            f.write('|--------|------------|-----------|-----------|\n')
            
            for w in windows:
                if w in stationarity_all:
                    scores = []
                    for node in node_names:
                        if node in stationarity_all[w]:
                            s = stationarity_all[w][node]
                            if isinstance(s, dict) and 'overall' in s:
                                overall_score = s['overall'].get('stationarity_score')
                                if isinstance(overall_score, (int, float)):
                                    scores.append(overall_score)
                    if scores:
                        f.write(f'| {w} | {np.mean(scores):.3f} | {np.min(scores):.3f} | {np.max(scores):.3f} |\n')
            f.write('\n')
        
        # System Stability Evolution (if Gamma available)
        section_num = 6 if stationarity_all else 5
        if has_gamma:
            f.write(f'## {section_num}. System Stability Evolution\n\n')
            f.write('*Minimum eigenvalue of Γ per window (positive = stable)*\n\n')
            f.write('| Window | Min λ | Status |\n')
            f.write('|--------|-------|--------|\n')
            
            for w in windows:
                if w in ou_results and 'Gamma' in ou_results[w]:
                    try:
                        eigs_re = np.real(np.linalg.eig(ou_results[w]['Gamma'])[0])
                        min_eig = float(np.min(eigs_re))
                        if min_eig >= 0.1:
                            status = '✓ Stable'
                        elif min_eig > 0:
                            status = '⚠ Marginal'
                        else:
                            status = '✗ Unstable'
                        f.write(f'| {w} | {min_eig:.4f} | {status} |\n')
                    except Exception:
                        f.write(f'| {w} | N/A | — |\n')
            f.write('\n')
        else:
            f.write(f'## {section_num}. System Stability Evolution\n\n')
            f.write('Unavailable: no OU drift matrices were supplied.\n\n')
        
        # Key Temporal Trends
        section_num = 5
        if stationarity_all:
            section_num += 1
        if has_gamma:
            section_num += 1
        f.write(f'## {section_num}. Key Temporal Trends\n\n')
        
        # GOF trend
        def _safe_gof_val(d, w):
            diag_w = diagnostics.get(w, {})
            gof_d = diag_w.get('gof') if isinstance(diag_w, dict) else None
            if isinstance(gof_d, dict):
                return gof_d.get('gof')
            return gof_d if isinstance(gof_d, (int, float)) else None
        
        gof_vals = [_safe_gof_val(diagnostics, w) for w in windows]
        gof_vals = [v for v in gof_vals if v is not None]
        if len(gof_vals) > 1:
            gof_trend = np.polyfit(range(len(gof_vals)), gof_vals, 1)[0]
            if abs(gof_trend) > 0.01:
                trend_str = 'improving' if gof_trend > 0 else 'degrading'
                f.write(f'- **Model quality:** {trend_str} (GOF trend: {gof_trend:+.3f} per window)\n')
            else:
                f.write(f'- **Model quality:** stable (GOF trend: {gof_trend:+.3f})\n')
        
        # IV-FDT component trends
        def _safe_metric(ou_results, w, key):
            entry = ou_results.get(w) if isinstance(ou_results, dict) else None
            if isinstance(entry, dict):
                m = entry.get('metrics') if isinstance(entry, dict) else None
                if isinstance(m, dict):
                    return m.get(key)
            return None
        
        I_total_vals = [_safe_metric(ou_results, w, 'I_total_rms') for w in windows]
        I_total_vals = [v for v in I_total_vals if v is not None]
        if len(I_total_vals) > 1:
            I_trend = np.polyfit(range(len(I_total_vals)), I_total_vals, 1)[0]
            if abs(I_trend) > 0.005:
                trend_str = 'increasing' if I_trend > 0 else 'decreasing'
                f.write(f'- **Nonequilibrium (total):** {trend_str} (trend: {I_trend:.6e})\n')
            else:
                f.write(f'- **Nonequilibrium (total):** stable\n')
        
        I_skew_vals = [_safe_metric(ou_results, w, 'I_skew_rms') for w in windows]
        I_skew_vals = [v for v in I_skew_vals if v is not None]
        if len(I_skew_vals) > 1:
            I_skew_trend = np.polyfit(range(len(I_skew_vals)), I_skew_vals, 1)[0]
            if abs(I_skew_trend) > 0.005:
                trend_str = 'increasing' if I_skew_trend > 0 else 'decreasing'
                f.write(f'- **Directional flow (skew):** {trend_str} (trend: {I_skew_trend:.6e})\n')
            else:
                f.write(f'- **Directional flow (skew):** stable (trend: {I_skew_trend:.6e})\n')
        
        # Most variable node
        f.write(f'\n### {section_num}.1 Most Variable Nodes\n\n')
        
        # Calculate coefficient of variation for each node's perturbability
        node_variability = {}
        for node in node_names:
            pert_vals = []
            for w in windows:
                if w in node_metrics_all and node in node_metrics_all[w]:
                    pert_vals.append(node_metrics_all[w][node]['perturbability'])
            if len(pert_vals) > 1:
                cv = np.std(pert_vals) / np.mean(pert_vals) if np.mean(pert_vals) > 0 else 0
                node_variability[node] = cv
        
        if node_variability:
            most_variable = max(node_variability, key=node_variability.get)
            least_variable = min(node_variability, key=node_variability.get)
            f.write(f'- **Most variable perturbability:** {most_variable} (CV = {node_variability[most_variable]:.3f})\n')
            f.write(f'- **Least variable perturbability:** {least_variable} (CV = {node_variability[least_variable]:.3f})\n')
        
        f.write('\n---\n\n')
        f.write('**Files generated:**\n')
        f.write(f'- Figures: `fig_*_{window_months}_month_windows_*.png`\n')
        f.write(f'- This summary: `{window_months}_month_windows_summary.md`\n')
        f.write(f'- Per-window details: `{window_months}_month_windows_by_window.md`\n')
        
    print(f'✓ {window_months}-month windows summary written to: {filepath}')


def write_window_by_window_details(
    block_results, window_months, node_names, output_dir):
    """
    Write detailed breakdown for each individual window.
    
    Parameters
    ----------
    block_results : dict
        Results from run_block_a2 or similar
        Expected keys: 'windows', 'ou_results', 'node_metrics', 'diagnostics'
        Optional key: 'stationarity' (per-window stationarity tests)
    window_months : int
        Window length
    node_names : list
        Node names
    output_dir : str
        Output directory
    """
    filepath = os.path.join(output_dir, f'{window_months}_month_windows_by_window.md')
    
    windows = block_results['windows']
    ou_results = block_results['ou_results']
    node_metrics_all = block_results['node_metrics']
    diagnostics = block_results['diagnostics']
    stationarity_all = block_results.get('stationarity', {})  # Optional
    
    with open(filepath, 'w') as f:
        # Header
        f.write(f'# Detailed Results by Window — {window_months}-month Windows\n\n')
        f.write(f'**Generated:** {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n\n')
        f.write('---\n\n')
        
        # Mathematical Framework Section
        f.write('## Mathematical Framework\n\n')
        f.write('### IV-FDT Definition\n\n')
        f.write('The IV-FDT matrix quantifies violations of the Fluctuation-Dissipation Theorem:\n\n')
        f.write('$$I_\\infty = V_\\infty - \\frac{1}{2} \\Gamma^{-1} Q$$\n\n')
        f.write('where $V_\\infty$ is the stationary covariance, $\\Gamma$ is the drift matrix, ')
        f.write('and $Q$ is the noise covariance.\n\n')
        
        f.write('### Global Metrics (RMS over all entries)\n\n')
        f.write('- **Self IV-FDT**: $I_{\\text{self}}^{\\text{RMS}} = \\sqrt{\\frac{1}{N} \\sum_i I_\\infty(i,i)^2}$ ')
        f.write('(diagonal violations)\n')
        f.write('- **Cross IV-FDT**: $I_{\\text{cross}}^{\\text{RMS}} = \\sqrt{\\frac{1}{N(N-1)} \\sum_{i \\neq j} I_\\infty(i,j)^2}$ ')
        f.write('(off-diagonal violations)\n')
        f.write('- **Total IV-FDT**: $I_{\\text{total}}^{\\text{RMS}} = \\sqrt{\\frac{1}{N^2} \\sum_{i,j} I_\\infty(i,j)^2}$ ')
        f.write('(overall violation magnitude)\n')
        f.write('- **Skew IV-FDT**: $I_{\\text{skew}}^{\\text{RMS}} = \\sqrt{\\frac{1}{N(N-1)} \\sum_{i \\neq j} \\left(\\frac{I_\\infty(i,j) - I_\\infty(j,i)}{2}\\right)^2}$ ')
        f.write('(directional heat flow)\n\n')
        
        f.write('### Node-Level Metrics (per node $i$)\n\n')
        f.write('- **Self**: $I_{\\text{self}}(i) = I_\\infty(i,i)$ (diagonal entry)\n')
        f.write('- **Cross**: $I_{\\text{cross}}(i) = \\sqrt{\\frac{1}{N-1} \\sum_{j \\neq i} I_\\infty(i,j)^2}$ ')
        f.write('(RMS of incoming violations)\n')
        f.write('- **Total**: $I_{\\text{total}}(i) = \\sqrt{\\frac{1}{N} \\sum_j I_\\infty(i,j)^2}$ ')
        f.write('(RMS of row $i$)\n')
        f.write('- **Skew**: $I_{\\text{skew}}(i) = \\sqrt{\\frac{1}{N-1} \\sum_{j \\neq i} \\left(\\frac{I_\\infty(i,j) - I_\\infty(j,i)}{2}\\right)^2}$ ')
        f.write('(directional flow involving $i$)\n')
        f.write('- **Perturbability**: $\\chi_\\infty(i) = \\sum_j [\\Gamma^{-1}]_{ji}$ ')
        f.write('(total system response to forcing at $i$)\n')
        f.write('- **Net Outflow**: $\\sum_j I^{\\text{anti}}(i,j)$ ')
        f.write('(positive = heat source, negative = heat sink)\n\n')
        
        f.write('---\n\n')
        
        # Per-window details
        for w_idx, w in enumerate(windows):
            f.write(f'## Window: {w}\n\n')
            
            if w not in ou_results:
                f.write('*No results available for this window.*\n\n')
                continue
            
            ou = ou_results[w] if isinstance(ou_results, dict) else {}
            diag = diagnostics.get(w, {}) if isinstance(diagnostics, dict) else {}
            nm = node_metrics_all.get(w, {}) if isinstance(node_metrics_all, dict) else {}
            stationarity = stationarity_all.get(w, {}) if isinstance(stationarity_all, dict) else {}
            
            # === 1. STATIONARITY (before GOF) ===
            # Always write the section header
            f.write('### 1. Stationarity Assessment\n\n')
            
            if stationarity:
                f.write('*Stationarity scores (0–1 scale): higher = more stationary*\n\n')
                f.write('| Node | ADF | KPSS | ERS | Confidence |\n')
                f.write('|------|-----|------|-----|-----------|\n')
                
                def _get_stationarity_val(s, *keys, default='N/A'):
                    """Safely extract nested stationarity values."""
                    try:
                        val = s
                        for k in keys:
                            if isinstance(val, dict):
                                val = val.get(k, default)
                            else:
                                return default
                        if val is None or val == default:
                            return default
                        return val
                    except (TypeError, AttributeError):
                        return default
                
                def _format_score(val, default='N/A'):
                    """Format stationarity score (0-1 range)."""
                    if val == default or not isinstance(val, (int, float)):
                        return default
                    return f'{val:.3f}'
                
                for node in node_names:
                    if node in stationarity:
                        s = stationarity[node]
                        adf_score = _get_stationarity_val(s, 'adf', 'score')
                        kpss_score = _get_stationarity_val(s, 'kpss', 'score')
                        ers_score = _get_stationarity_val(s, 'ers', 'score')
                        confidence = _get_stationarity_val(s, 'overall', 'confidence', default='N/A')
                        f.write(f'| {node} | {_format_score(adf_score)} | {_format_score(kpss_score)} | '
                               f'{_format_score(ers_score)} | {confidence} |\n')
                f.write('\n')
            else:
                f.write('*(Stationarity data not available - add "stationarity" key to block_results)*\n\n')
                f.write('*To include stationarity tests, ensure `block_results` contains:*\n')
                f.write('```python\n')
                f.write('block_results["stationarity"][window_label][node_name] = {\n')
                f.write('    "adf": {"score": ..., "p_value": ...},\n')
                f.write('    "kpss": {"score": ..., "p_value": ...},\n')
                f.write('    "ers": {"score": ..., "p_value": ...},\n')
                f.write('    "overall": {"stationary": bool, "confidence": str}\n')
                f.write('}\n')
                f.write('```\n')
                f.write('*Scores range 0–1, where higher = more stationary (used in plots)*\n\n')
            
            # === 2. MODEL QUALITY (GOF) ===
            gof_d = diag.get('gof') if isinstance(diag, dict) else None
            if isinstance(gof_d, dict):
                gof_score = gof_d.get('gof')
                if gof_score is not None and isinstance(gof_score, (int, float)):
                    status_emoji = '✓' if gof_score >= 0.7 else ('⚠' if gof_score >= 0.4 else '✗')
                    f.write(f'### 2. Model Quality: {status_emoji} GOF = {gof_score:.3f}\n\n')
                    
                    # GOF breakdown
                    t1 = gof_d.get('gof_tier1', np.nan)
                    t2 = gof_d.get('gof_tier2', np.nan)
                    t3 = gof_d.get('gof_tier3', np.nan)
                    if not any(np.isnan([t1, t2, t3])):
                        f.write(f'**Breakdown:** T1: {t1:.3f} + T2: {t2:.3f} + T3: {t3:.3f}\n\n')
                else:
                    f.write(f'### 2. Model Quality\n\n**GOF Score:** {gof_d}\n\n')
            elif gof_d is not None:
                f.write(f'### 2. Model Quality\n\n**GOF Score:** {gof_d}\n\n')
            else:
                f.write(f'### 2. Model Quality\n\n**GOF Score:** N/A\n\n')
            
            # === 3. SYSTEM STABILITY ===
            # Always write the section header
            f.write('### 3. System Stability\n\n')
            
            if 'Gamma' in ou:
                try:
                    eigs_re = np.real(np.linalg.eig(ou['Gamma'])[0])
                    all_stable = bool(np.all(eigs_re > 0))
                    min_eig = float(np.min(eigs_re))
                    
                    if all_stable:
                        if min_eig >= 0.1:
                            f.write('**Status:** ✓ Stable (all eigenvalues > 0)\n\n')
                            f.write(f'- **Minimum damping rate (λ_min):** {min_eig:.4f}\n\n')
                        else:
                            f.write(f'**Status:** ⚠ Marginally Stable (min λ = {min_eig:.4f} < 0.1)\n\n')
                            f.write('*System is stable but has slow decay modes.*\n\n')
                    else:
                        f.write(f'**Status:** ✗ Unstable (min λ = {min_eig:.4f} ≤ 0)\n\n')
                        f.write('*System has unstable or non-decaying modes.*\n\n')
                except Exception as e:
                    f.write(f'*(Stability analysis failed: {str(e)})*\n\n')
            else:
                f.write('*(Gamma matrix not available - check that ou_results[window] contains "Gamma" key)*\n\n')
            
            # === 4. GLOBAL METRICS (expanded) ===
            m = ou.get('metrics') if isinstance(ou, dict) else {}
            if isinstance(m, dict):
                f.write('### 4. Global Nonequilibrium Metrics\n\n')
                f.write('| Metric | Value | Interpretation |\n')
                f.write('|--------|-------|----------------|\n')
                
                def _fmt_metric(key, label, interp):
                    val = m.get(key)
                    if isinstance(val, (int, float)):
                        f.write(f'| {label} | {val:.6e} | {interp} |\n')
                
                _fmt_metric('I_self_rms', '$I_{\\text{self}}^{\\text{RMS}}$', 'Diagonal violations')
                _fmt_metric('I_cross_rms', '$I_{\\text{cross}}^{\\text{RMS}}$', 'Off-diagonal violations')
                _fmt_metric('I_total_rms', '$I_{\\text{total}}^{\\text{RMS}}$', 'Overall magnitude')
                _fmt_metric('I_skew_rms', '$I_{\\text{skew}}^{\\text{RMS}}$', 'Directional heat flow')
                
                ratio = m.get('ratio_anti_sym')
                if isinstance(ratio, (int, float)):
                    f.write(f'| Ratio anti/sym | {ratio:.3f} | Directionality vs. magnitude |\n')
                f.write('\n')
            else:
                f.write('### 4. Global Metrics\n\n*(Not available)*\n\n')
            
            # === 5. NODE-LEVEL METRICS (expanded) ===
            if nm:
                f.write('### 5. Node-Level Metrics\n\n')
                f.write('| Node | $I_{\\text{total}}$ | $I_{\\text{self}}$ | $I_{\\text{cross}}$ | ')
                f.write('$I_{\\text{skew}}$ | Perturbability | Net Outflow |\n')
                f.write('|------|---------------------|-------------------|---------------------|')
                f.write('-------------------|----------------|-------------|\n')
                
                for node in node_names:
                    if node in nm:
                        n = nm[node]
                        I_total = n['I_total']
                        I_self = n['I_self']
                        I_cross = n['I_cross']
                        I_skew = n['I_skew']
                        pert = n['perturbability']
                        net_out = n['net_outflow']
                        
                        f.write(f'| {node} | {I_total:.4e} | {I_self:.4e} | {I_cross:.4e} | ')
                        f.write(f'{I_skew:.4e} | {pert:.4e} | {net_out:.4e} |\n')
                f.write('\n')
                
                # === 6. KEY NODES (Most Influential / Most Influenceable) ===
                f.write('### 6. Key Nodes\n\n')
                
                # Most influential (highest net outflow = heat source)
                net_outflows = {node: nm[node].get('net_outflow', 0.0) 
                               for node in node_names if node in nm}
                if net_outflows:
                    most_influential = max(net_outflows, key=net_outflows.get)
                    f.write(f'- **Most Influential (heat source):** {most_influential} ')
                    f.write(f'(net outflow = {net_outflows[most_influential]:.4e})\n')
                
                # Most influenceable (highest perturbability)
                perturbabilities = {node: nm[node].get('perturbability', 0.0) 
                                   for node in node_names if node in nm}
                if perturbabilities:
                    most_influenceable = max(perturbabilities, key=perturbabilities.get)
                    f.write(f'- **Most Influenceable (most sensitive):** {most_influenceable} ')
                    f.write(f'(perturbability = {perturbabilities[most_influenceable]:.4e})\n')
                
                # Largest heat sink (most negative net outflow)
                if net_outflows:
                    largest_sink = min(net_outflows, key=net_outflows.get)
                    if net_outflows[largest_sink] < -1e-6:  # Only report if significantly negative
                        f.write(f'- **Largest Heat Sink:** {largest_sink} ')
                        f.write(f'(net outflow = {net_outflows[largest_sink]:.4e})\n')
                
                f.write('\n')
            
            # === 7. COMPARISON TO PREVIOUS WINDOW ===
            if w_idx > 0:
                prev_w = windows[w_idx - 1]
                if prev_w in ou_results and prev_w in diagnostics:
                    f.write('### 7. Changes from Previous Window\n\n')
                    
                    # GOF change
                    prev_gof_d = diagnostics.get(prev_w, {}).get('gof', {})
                    if isinstance(gof_d, dict) and isinstance(prev_gof_d, dict):
                        curr_gof = gof_d.get('gof')
                        prev_gof = prev_gof_d.get('gof')
                        if curr_gof is not None and prev_gof is not None:
                            gof_change = ((curr_gof - prev_gof) / prev_gof) * 100
                            trend = 'improved' if gof_change > 1 else ('degraded' if gof_change < -1 else 'stable')
                            f.write(f'- **Model quality:** {trend} ({gof_change:+.1f}%)\n')
                    
                    # Nonequilibrium change
                    prev_m = ou_results[prev_w].get('metrics', {})
                    if isinstance(m, dict) and isinstance(prev_m, dict):
                        curr_I = m.get('I_total_rms')
                        prev_I = prev_m.get('I_total_rms')
                        if curr_I is not None and prev_I is not None and prev_I > 0:
                            I_change = ((curr_I - prev_I) / prev_I) * 100
                            trend = 'increased' if I_change > 5 else ('decreased' if I_change < -5 else 'stable')
                            f.write(f'- **Nonequilibrium:** {trend} ({I_change:+.1f}%)\n')
                    
                    f.write('\n')
            
            f.write('---\n\n')
    
    print(f'✓ {window_months}-month windows by-window details written to: {filepath}')

