"""
Shared analysis modules for the linear-Hopf / FDT whole-brain pipeline.

Previously these lived flat at the project root as `functions_*.py`, reached by
`sys.path.insert`. The `_v1` / `_v4` suffixes they carried were manual version
control and were dropped when the package was created (2026-09-10); git now
serves that purpose.

    old flat module                                     -> new
    functions_FDT_IVFDT_analytic_asymptotic_metrics_v4  -> fdt.ivfdt_metrics
    functions_FDT_Dij_Pj_analytic_v1                    -> fdt.dij_pj
    functions_FDT_YEO7_networks                         -> fdt.yeo7
    functions_FDT_block_features                        -> fdt.block_features
    functions_FDT_perturbability_plots_v1               -> fdt.perturbability_plots
    functions_STAT_gof_metrics_v1                       -> fdt.gof_metrics
    functions_STAT_compute_p_value_v1                   -> fdt.pvalues
    functions_PLOT_box_swarm_halfviolin_v4              -> fdt.boxswarm
    plot_config                                         -> fdt.plot_config
"""
__version__ = "0.1.0"
