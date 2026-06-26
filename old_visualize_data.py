#!/usr/bin/env python3
"""
Data Loading and Visualization Script for Euler and Heat Equations

This script loads data from HDF5 files generated for the neural PDE solver experiments
and creates comprehensive visualizations of the Euler (E_EULER), Heat (E_HEAT), and Heat+Euler (E_HE) equation datasets.
"""

import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.colors import Normalize
import argparse
from typing import Dict, List, Tuple
import seaborn as sns

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class PDEDataLoader:
    """Load and manage PDE dataset from HDF5 files"""
    
    def __init__(self, data_path: str):
        """
        Initialize data loader
        Args:
            data_path: Path to HDF5 data file
        """
        self.data_path = data_path
        self.data = None
        self.metadata = {}
        self._load_data()
    
    def _load_data(self):
        """Load data from HDF5 file"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Data file not found: {self.data_path}")
        
        with h5py.File(self.data_path, 'r') as f:
            # Load available modes (train, valid, test)
            self.modes = list(f.keys())
            print(f"Available modes: {self.modes}")
            
            # Use first available mode for initial inspection
            mode = self.modes[0]
            mode_data = f[mode]
            
            # Get available datasets/resolutions
            self.datasets = [key for key in mode_data.keys() if key.startswith('pde_')]
            print(f"Available datasets: {self.datasets}")
            
            # Load metadata from first dataset
            if self.datasets:
                dataset_key = self.datasets[0]
                attrs = dict(mode_data[dataset_key].attrs)
                self.metadata = {
                    'dt': mode_data.get('dt', None),
                    'dx': mode_data.get('dx', None),
                    'nt': attrs.get('nt', None),
                    'nx': attrs.get('nx', None),
                    'tmin': attrs.get('tmin', None),
                    'tmax': attrs.get('tmax', None),
                    'x': mode_data.get('x', None),
                    't': mode_data.get('t', None)
                }
                
                # Load experiment metadata if available
                if hasattr(mode_data, 'attrs'):
                    exp_attrs = dict(mode_data.attrs)
                    self.metadata.update(exp_attrs)
                
                print(f"Loaded metadata: {self.metadata}")
    
    def load_sample(self, mode: str = None, dataset: str = None, idx: int = 0) -> Dict:
        """
        Load a single sample from the dataset
        Args:
            mode: Data mode (train/valid/test)
            dataset: Dataset resolution key
            idx: Sample index
        Returns:
            Dictionary containing sample data
        """
        if mode is None:
            mode = self.modes[0]
        if dataset is None:
            dataset = 'pde_250-256' if 'pde_250-256' in self.datasets else self.datasets[0]
            
        with h5py.File(self.data_path, 'r') as f:
            mode_data = f[mode]
            
            # Load trajectory data
            u_data = mode_data[dataset][idx]
            
            # Load parameters
            params = {}
            param_keys = ['alpha', 'beta', 'gamma', 'A', 'omega', 'phi', 'l']
            for key in param_keys:
                if key in mode_data:
                    params[key] = mode_data[key][idx]
            
            # Load coordinate arrays for this sample
            x_coords = mode_data['x'][idx] if 'x' in mode_data else np.linspace(0, 1, u_data.shape[-1])
            t_coords = mode_data['t'][idx] if 't' in mode_data else np.linspace(0, 1, u_data.shape[0])
            
            return {
                'u': u_data,
                'parameters': params,
                'metadata': self.metadata,
                'x': x_coords,
                't': t_coords
            }
    
    def get_statistics(self, mode: str = None, dataset: str = None) -> Dict:
        """Get dataset statistics"""
        if mode is None:
            mode = self.modes[0]
        if dataset is None:
            dataset = 'pde_250-256' if 'pde_250-256' in self.datasets else self.datasets[0]
            
        with h5py.File(self.data_path, 'r') as f:
            mode_data = f[mode]
            u_data = mode_data[dataset][:]
            
            stats = {
                'n_samples': u_data.shape[0],
                'n_timesteps': u_data.shape[1],
                'n_spatial': u_data.shape[2],
                'mean': np.mean(u_data),
                'std': np.std(u_data),
                'min': np.min(u_data),
                'max': np.max(u_data)
            }
            
            # Parameter statistics
            param_keys = ['alpha', 'beta', 'gamma']
            for key in param_keys:
                if key in mode_data:
                    params = mode_data[key][:]
                    stats[f'{key}_mean'] = np.mean(params)
                    stats[f'{key}_std'] = np.std(params)
                    stats[f'{key}_min'] = np.min(params)
                    stats[f'{key}_max'] = np.max(params)
                    
            return stats

def create_trajectory_snapshots(data_loader: PDEDataLoader, equation_type: str, 
                              output_dir: str = "plots", n_samples: int = 3,
                              n_snapshots: int = 6):
    """
    Create trajectory snapshots showing each sample in its own subplot (LPSDA style)
    Args:
        data_loader: PDEDataLoader instance
        equation_type: Type of equation ('euler', 'heat', etc.)
        output_dir: Directory to save plots
        n_samples: Number of samples to show in separate subplots
        n_snapshots: Number of time snapshots to show
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Load samples from first available mode and dataset
    mode = data_loader.modes[0]
    dataset = data_loader.datasets[0]
    
    print(f"Creating trajectory snapshots for {equation_type} equation...")
    print(f"Using mode: {mode}, dataset: {dataset}")
    
    # Get dataset statistics for consistent color scaling
    stats = data_loader.get_statistics(mode, dataset)
    n_available_samples = min(n_samples, stats['n_samples'])
    
    # Load first sample to get time structure
    first_sample = data_loader.load_sample(mode, dataset, 0)
    time_indices = np.linspace(0, len(first_sample['t'])-1, n_snapshots, dtype=int)
    
    # Find global min/max across all samples for consistent scaling
    vmin, vmax = float('inf'), float('-inf')
    for i in range(n_available_samples):
        sample = data_loader.load_sample(mode, dataset, i)
        vmin = min(vmin, np.min(sample['u']))
        vmax = max(vmax, np.max(sample['u']))
    
    # Create separate subplot for each sample
    fig, axes = plt.subplots(n_available_samples, 2, figsize=(16, 6 * n_available_samples))
    
    # Ensure axes is 2D even for single sample
    if n_available_samples == 1:
        axes = axes.reshape(1, -1)
    
    colors = plt.cm.viridis(np.linspace(0, 1, n_snapshots))
    
    for sample_idx in range(n_available_samples):
        sample = data_loader.load_sample(mode, dataset, sample_idx)
        u, x, t = sample['u'], sample['x'], sample['t']
        params = sample['parameters']
        
        # Left subplot: Heatmap of trajectory evolution
        im = axes[sample_idx, 0].imshow(u, aspect='auto', cmap='RdBu_r', 
                                       extent=[x[0], x[-1], t[-1], t[0]], 
                                       vmin=vmin, vmax=vmax)
        
        # Format parameter string for title
        param_str = ', '.join([f'{k}={v:.3f}' for k, v in params.items() 
                              if k in ['alpha', 'beta', 'gamma']])
        axes[sample_idx, 0].set_title(f'Sample {sample_idx}: Trajectory Evolution ({param_str})')
        axes[sample_idx, 0].set_xlabel('Spatial coordinate (x)')
        axes[sample_idx, 0].set_ylabel('Time (t)')
        
        # Add horizontal lines at snapshot times
        for t_idx in time_indices:
            axes[sample_idx, 0].axhline(y=t[t_idx], color='white', linestyle='--', alpha=0.8, linewidth=1)
        
        # Add colorbar for each heatmap
        cbar = plt.colorbar(im, ax=axes[sample_idx, 0])
        cbar.set_label('Solution u(x,t)')
        
        # Right subplot: Trajectory snapshots at different times
        for i, (t_idx, color) in enumerate(zip(time_indices, colors)):
            # Adjust time index if samples have different time dimensions
            actual_t_idx = min(t_idx, u.shape[0] - 1)
            
            axes[sample_idx, 1].plot(x, u[actual_t_idx, :], color=color, linewidth=2,
                                   alpha=0.8, label=f't = {t[actual_t_idx]:.3f}')
        
        axes[sample_idx, 1].set_title(f'Sample {sample_idx}: Trajectory Snapshots ({param_str})')
        axes[sample_idx, 1].set_xlabel('Spatial coordinate (x)')
        axes[sample_idx, 1].set_ylabel('u(x,t)')
        axes[sample_idx, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[sample_idx, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/{equation_type}_trajectory_snapshots.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Saved {equation_type} trajectory snapshots to {output_dir}/")

def main():
    """Main function to run data loading and visualization"""
    parser = argparse.ArgumentParser(description='Load and visualize PDE data')
    parser.add_argument('--data_dir', type=str, default='data', 
                       help='Directory containing HDF5 data files')
    parser.add_argument('--output_dir', type=str, default='plots',
                       help='Output directory for plots')
    parser.add_argument('--n_samples', type=int, default=6,
                       help='Number of samples to visualize')
    
    args = parser.parse_args()
    
    # Data files for different equations
    data_files = {
        'all': 'CE_train_E_ALL.h5',
        'bg': 'CE_train_E_BG.h5',
        'disp': 'CE_train_E_DISP.h5',
        'ed': 'CE_train_E_ED.h5',
        'euler': 'E_EULER_train_32.h5',
        'heat_euler': 'CE_train_E_HE.h5',
        'heat': 'E_HEAT_train_32.h5'
    }
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process each equation type
    for equation_type, filename in data_files.items():
        data_path = os.path.join(args.data_dir, filename)
        
        if os.path.exists(data_path):
            print(f"\n=== Processing {equation_type.upper()} equation data ===")
            
            # Load data
            data_loader = PDEDataLoader(data_path)
            
            # Create trajectory snapshots
            create_trajectory_snapshots(data_loader, equation_type, 
                                      args.output_dir, args.n_samples)
            
            # Print summary
            stats = data_loader.get_statistics()
            print(f"\n{equation_type.upper()} Dataset Summary:")
            print(f"  Samples: {stats['n_samples']}")
            print(f"  Time steps: {stats['n_timesteps']}")
            print(f"  Spatial points: {stats['n_spatial']}")
            print(f"  Value range: [{stats['min']:.3f}, {stats['max']:.3f}]")
            if 'alpha_mean' in stats:
                print(f"  Alpha range: [{stats['alpha_min']:.3f}, {stats['alpha_max']:.3f}]")
            if 'beta_mean' in stats:
                print(f"  Beta range: [{stats['beta_min']:.3f}, {stats['beta_max']:.3f}]")
            if 'gamma_mean' in stats:
                print(f"  Gamma range: [{stats['gamma_min']:.3f}, {stats['gamma_max']:.3f}]")
                
        else:
            print(f"Warning: {data_path} not found. Skipping {equation_type} equation.")
    
    print(f"\nAll visualizations saved to: {args.output_dir}")

if __name__ == "__main__":
    main()