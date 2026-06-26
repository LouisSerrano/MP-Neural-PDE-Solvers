import h5py
import numpy as np

def detailed_parameter_analysis(filename):
    """Detailed analysis of parameter variation and batch processing"""
    
    with h5py.File(filename, 'r') as f:
        # Get the appropriate group
        if 'train' in f.keys():
            group = f['train']
            group_name = 'train'
        elif 'valid' in f.keys():
            group = f['valid']
            group_name = 'valid'
        elif 'test' in f.keys():
            group = f['test']
            group_name = 'test'
        else:
            return
            
        alpha_values = group['alpha'][:]
        A_values = group['A'][:]  # Initial condition parameters
        omega_values = group['omega'][:]
        
        print(f"\n=== {filename} - {group_name.upper()} ===")
        print(f"Total samples: {len(alpha_values)}")
        
        # Check exact alpha parameter changes
        print(f"\nAlpha parameter pattern:")
        unique_alphas, first_indices = np.unique(alpha_values, return_index=True)
        sorted_indices = np.argsort(first_indices)
        
        for i in sorted_indices:
            alpha_val = unique_alphas[i]
            first_idx = first_indices[i]
            count = np.sum(alpha_values == alpha_val)
            
            # Find consecutive samples with same alpha
            alpha_indices = np.where(alpha_values == alpha_val)[0]
            consecutive_groups = []
            current_group = [alpha_indices[0]]
            
            for j in range(1, len(alpha_indices)):
                if alpha_indices[j] == alpha_indices[j-1] + 1:
                    current_group.append(alpha_indices[j])
                else:
                    consecutive_groups.append(current_group)
                    current_group = [alpha_indices[j]]
            consecutive_groups.append(current_group)
            
            print(f"  α={alpha_val:.3f}: {count} samples, groups: {[f'{g[0]}-{g[-1]}' for g in consecutive_groups]}")
        
        # Check if parameters change every 16 samples
        print(f"\nBatch size analysis (checking if params change every 16 samples):")
        batch_size = 16
        for start_idx in range(0, min(64, len(alpha_values)), batch_size):
            end_idx = min(start_idx + batch_size, len(alpha_values))
            batch_alphas = alpha_values[start_idx:end_idx]
            batch_A = A_values[start_idx:end_idx]
            
            unique_alpha_in_batch = np.unique(batch_alphas)
            alpha_changes_in_batch = len(unique_alpha_in_batch) > 1
            
            # Check if A values are identical within batch (they shouldn't be)
            A_identical_in_batch = np.allclose(batch_A, batch_A[0:1], atol=1e-10)
            
            print(f"  Samples {start_idx:2d}-{end_idx-1:2d}: α={batch_alphas[0]:.3f} (changes: {alpha_changes_in_batch}), A_identical: {A_identical_in_batch}")

# Analyze different files
files = [
    '/mnt/home/lserrano/MP-Neural-PDE-Solvers/data/E_EULER_train_32.h5',
    '/mnt/home/lserrano/MP-Neural-PDE-Solvers/data/E_EULER_valid.h5'
]

for filename in files:
    detailed_parameter_analysis(filename)