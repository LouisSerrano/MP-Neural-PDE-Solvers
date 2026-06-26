import h5py
import numpy as np
import matplotlib.pyplot as plt

def analyze_euler_data(filename):
    """Analyze E_EULER data for solution validity and parameter variation"""
    
    with h5py.File(filename, 'r') as f:
        # Get the dataset structure
        print(f"File: {filename}")
        print(f"Keys: {list(f.keys())}")
        
        # Access the train/valid/test group
        if 'train' in f.keys():
            group = f['train']
        elif 'valid' in f.keys():
            group = f['valid']
        elif 'test' in f.keys():
            group = f['test']
        else:
            print("No standard group found")
            return
            
        print(f"Group keys: {list(group.keys())}")
        
        # Load data
        pde_key = [k for k in group.keys() if k.startswith('pde_')][0]
        solutions = group[pde_key][:]
        alpha_values = group['alpha'][:]
        
        print(f"\nData shape: {solutions.shape}")
        print(f"Alpha values shape: {alpha_values.shape}")
        print(f"Alpha range: [{alpha_values.min():.3f}, {alpha_values.max():.3f}]")
        
        # Check for invalid solutions (NaN, Inf)
        nan_count = np.sum(np.isnan(solutions))
        inf_count = np.sum(np.isinf(solutions))
        print(f"NaN values: {nan_count}")
        print(f"Inf values: {inf_count}")
        
        # Check solution statistics
        solution_mins = np.min(solutions, axis=(1,2))
        solution_maxs = np.max(solutions, axis=(1,2))
        solution_stds = np.std(solutions, axis=(1,2))
        
        print(f"\nSolution statistics:")
        print(f"Min values range: [{solution_mins.min():.3f}, {solution_mins.max():.3f}]")
        print(f"Max values range: [{solution_maxs.min():.3f}, {solution_maxs.max():.3f}]")
        print(f"Std values range: [{solution_stds.min():.3f}, {solution_stds.max():.3f}]")
        
        # Check for extreme gradients (shock indicators)
        grad_x = np.gradient(solutions, axis=2)
        max_gradients = np.max(np.abs(grad_x), axis=(1,2))
        print(f"Max spatial gradients: [{max_gradients.min():.3f}, {max_gradients.max():.3f}]")
        
        # Check alpha parameter variation
        print(f"\nAlpha parameter analysis:")
        print(f"First 20 alpha values: {alpha_values[:20]}")
        
        # Check if alpha changes every 16 samples (as questioned)
        if len(alpha_values) >= 32:
            print(f"Alpha at indices 0-15: {alpha_values[0]} to {alpha_values[15]}")
            print(f"Alpha at indices 16-31: {alpha_values[16]} to {alpha_values[31]}")
            
        # Count unique alpha values and their distribution
        unique_alphas, counts = np.unique(alpha_values, return_counts=True)
        print(f"Number of unique alpha values: {len(unique_alphas)}")
        print(f"Samples per alpha value: {counts}")
        
        return {
            'solutions': solutions,
            'alpha_values': alpha_values,
            'nan_count': nan_count,
            'inf_count': inf_count,
            'max_gradients': max_gradients,
            'solution_stats': {'mins': solution_mins, 'maxs': solution_maxs, 'stds': solution_stds}
        }

# Analyze different E_EULER files
files_to_analyze = [
    '/mnt/home/lserrano/MP-Neural-PDE-Solvers/data/E_EULER_train_32.h5',
    '/mnt/home/lserrano/MP-Neural-PDE-Solvers/data/E_EULER_valid.h5',
    '/mnt/home/lserrano/MP-Neural-PDE-Solvers/data/E_EULER_test.h5'
]

results = {}
for file in files_to_analyze:
    try:
        results[file] = analyze_euler_data(file)
        print("="*60)
    except Exception as e:
        print(f"Error analyzing {file}: {e}")
        print("="*60)