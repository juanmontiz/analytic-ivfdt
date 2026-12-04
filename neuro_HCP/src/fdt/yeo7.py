"""
Functions for YEO7 network analysis of FDT metrics
Based on dbs80_labels_YEO7.csv mapping
"""

import numpy as np
import pandas as pd
from pathlib import Path


def load_yeo7_mapping(csv_path=None):
    """
    Load the dbs80 to YEO7 network mapping.
    
    Parameters
    ----------
    csv_path : str or Path, optional
        Path to dbs80_labels_YEO7.csv. If None, uses default location.
    
    Returns
    -------
    df : pandas.DataFrame
        DataFrame with columns: index, label, class, yeo7_network
    yeo7_to_indices : dict
        Dictionary mapping YEO7 network names to lists of parcel indices (0-based)
    yeo7_to_labels : dict
        Dictionary mapping YEO7 network names to lists of parcel labels
    """
    if csv_path is None:
        # Anchored on the repo root, not the cwd: stage notebooks run from
        # their own directories and a cwd-relative default silently misses.
        from fdt.config import PROJECT_ROOT
        csv_path = PROJECT_ROOT / 'dk62_labels_YEO7.csv'
    
    df = pd.read_csv(csv_path)
    
    # Create mapping dictionaries (convert to 0-based indexing)
    yeo7_to_indices = {}
    yeo7_to_labels = {}
    
    n_total = len(df)
    n_dropped = int(df['yeo7_network'].isna().sum())
    
    for network in df['yeo7_network'].unique():
        if pd.isna(network):
            continue  # Skip subcortical regions with NA
        
        network_name = str(network)
        mask = df['yeo7_network'] == network
        indices = df.loc[mask, 'index'].values - 1  # Convert to 0-based
        labels = df.loc[mask, 'label'].values
        
        yeo7_to_indices[network_name] = indices
        yeo7_to_labels[network_name] = labels
    
    n_kept = n_total - n_dropped
    print(f"  [load_yeo7_mapping] Dropped {n_dropped} subcortical/NA parcels from {n_total} total; kept {n_kept} cortical parcels")
    return df, yeo7_to_indices, yeo7_to_labels


def get_yeo7_network_names():
    """
    Get the list of YEO7 network names.
    
    Returns
    -------
    list
        List of YEO7 network names
    """
    return [
        'Vis',      # Visual
        'SomMot',   # Somatomotor
        'DorsAttn', # Dorsal Attention
        'SalVentAttn',  # Salience/Ventral Attention
        'Limbic',   # Limbic
        'Cont',     # Frontoparietal Control
        'Default'   # Default Mode
    ]


def get_yeo7_network_full_names():
    """
    Get the full names of YEO7 networks.
    
    Returns
    -------
    dict
        Dictionary mapping short names to full names
    """
    return {
        'Vis': 'Visual',
        'SomMot': 'Somatomotor',
        'DorsAttn': 'Dorsal Attention',
        'SalVentAttn': 'Salience/Ventral Attention',
        'Limbic': 'Limbic',
        'Cont': 'Frontoparietal Control',
        'Default': 'Default Mode'
    }


def aggregate_metric_to_networks(metric_array, yeo7_to_indices, axis=-1, keepdims=False):
    """
    Aggregate a parcel-level metric to YEO7 network level by averaging.
    
    Parameters
    ----------
    metric_array : numpy.ndarray
        Array with parcel dimension (e.g., shape (n_parcels,) or (n_subjects, n_parcels))
    yeo7_to_indices : dict
        Dictionary mapping YEO7 network names to lists of parcel indices (0-based)
    axis : int, optional
        Axis along which to aggregate (default: -1, the last axis)
    keepdims : bool, optional
        Whether to keep the aggregated dimension (default: False)
    
    Returns
    -------
    network_metrics : dict
        Dictionary mapping YEO7 network names to aggregated metric arrays
    """
    network_metrics = {}
    
    for network_name, indices in yeo7_to_indices.items():
        # Take mean across parcels in this network
        network_data = np.take(metric_array, indices, axis=axis)
        network_metrics[network_name] = np.mean(network_data, axis=axis, keepdims=keepdims)
    
    return network_metrics


def aggregate_group_metrics_to_networks(group_data, metric_name, yeo7_to_indices):
    """
    Aggregate group-level FDT metrics to YEO7 networks.
    
    Parameters
    ----------
    group_data : dict
        Dictionary of loaded group data for each task
    metric_name : str
        Name of the metric to aggregate (e.g., 'I_inf_var_global_self_RMS_group')
    yeo7_to_indices : dict
        Dictionary mapping YEO7 network names to lists of parcel indices
    
    Returns
    -------
    network_metrics : dict
        Dictionary mapping task names to dictionaries of network-level metrics
    """
    network_metrics = {}
    
    for task_name, data in group_data.items():
        if metric_name not in data:
            continue
        
        metric = data[metric_name]
        network_metrics[task_name] = aggregate_metric_to_networks(
            metric, yeo7_to_indices, axis=-1, keepdims=False
        )
    
    return network_metrics


def aggregate_subject_metrics_to_networks(subject_data, metric_name, yeo7_to_indices):
    """
    Aggregate subject-level FDT metrics to YEO7 networks.
    
    Parameters
    ----------
    subject_data : dict
        Dictionary of loaded subject data for each task
    metric_name : str
        Name of the metric to aggregate (e.g., 'I_inf_var_global_self_RMS_sub')
    yeo7_to_indices : dict
        Dictionary mapping YEO7 network names to lists of parcel indices
    
    Returns
    -------
    network_metrics : dict
        Dictionary mapping task names to dictionaries of network-level metrics
        Each network metric has shape (n_subjects,)
    """
    network_metrics = {}
    
    for task_name, data in subject_data.items():
        if metric_name not in data:
            continue
        
        metric = data[metric_name]
        # For subject data, we average across parcels for each subject
        network_metrics[task_name] = {}
        
        for network_name, indices in yeo7_to_indices.items():
            network_data = metric[:, indices]  # Shape: (n_subjects, n_parcels_in_network)
            network_metrics[task_name][network_name] = np.mean(network_data, axis=1)
    
    return network_metrics


def get_cortical_yeo7_indices(yeo7_to_indices, df_mapping):
    """
    Get YEO7 indices for cortical regions only (excluding subcortical).
    
    Parameters
    ----------
    yeo7_to_indices : dict
        Dictionary mapping YEO7 network names to lists of parcel indices
    df_mapping : pandas.DataFrame
        DataFrame with parcel mapping information
    
    Returns
    -------
    cortical_yeo7_to_indices : dict
        Dictionary with only cortical parcels for each network
    """
    cortical_yeo7_to_indices = {}
    
    for network_name, indices in yeo7_to_indices.items():
        # Get labels for this network
        cortical_indices = []
        for idx in indices:
            # Check if this parcel is cortical (yeo7_network is not NA)
            # Use .iloc for positional access — indices are parcel ordinals,
            # not DataFrame row labels (which may differ after filtering).
            if not pd.isna(df_mapping.iloc[idx]['yeo7_network']):
                cortical_indices.append(idx)
        cortical_yeo7_to_indices[network_name] = np.array(cortical_indices)
    
    return cortical_yeo7_to_indices


def create_network_metric_arrays(network_metrics_dict, network_order=None):
    """
    Convert network metrics dictionary to arrays for plotting.
    
    Parameters
    ----------
    network_metrics_dict : dict
        Dictionary mapping task names to network metrics
    network_order : list, optional
        Order of networks for consistent plotting
    
    Returns
    -------
    arrays : list
        List of arrays, one per task, with network values
    network_names : list
        List of network names in the order used
    """
    if network_order is None:
        network_order = get_yeo7_network_names()
    
    arrays = []
    for task_name, networks in network_metrics_dict.items():
        task_array = np.array([networks.get(net, np.nan) for net in network_order])
        arrays.append(task_array)
    
    return arrays, network_order


def coarse_grain_matrix_to_yeo7(matrix, yeo7_to_indices, network_order=None):
    """
    Collapse a (NPARCELS × NPARCELS) matrix to (N_NETS × N_NETS)
    by averaging entries within each network block.

    Parameters
    ----------
    matrix : (N, N) array
        Full-resolution parcel-level matrix.
    yeo7_to_indices : dict
        Mapping network_name -> np.ndarray of 0-based parcel indices.
    network_order : list, optional
        Order of networks for rows/columns. Defaults to yeo7_to_indices keys.

    Returns
    -------
    coarse : (K, K) array
        Block-averaged matrix, where K = len(network_order).
    """
    matrix = np.asarray(matrix, dtype=float)

    if network_order is None:
        network_order = list(yeo7_to_indices.keys())

    K = len(network_order)
    coarse = np.full((K, K), np.nan)

    for i, ni in enumerate(network_order):
        ii = np.asarray(yeo7_to_indices[ni], dtype=int)
        for j, nj in enumerate(network_order):
            jj = np.asarray(yeo7_to_indices[nj], dtype=int)
            coarse[i, j] = np.nanmean(matrix[np.ix_(ii, jj)])

    return coarse

