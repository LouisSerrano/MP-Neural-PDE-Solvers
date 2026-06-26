import h5py
import numpy as np
import matplotlib.pyplot as plt

def visualize_euler_solutions(filename, sample_indices=[0, 15, 16, 31]):
    """Visualize specific E_EULER solutions to check for shocks and validity"""
    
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
            
        pde_key = [k for k in group.keys() if k.startswith('pde_')][0]
        solutions = group[pde_key][:]
        alpha_values = group['alpha'][:]
        t = group['t'][0]  # Time array
        x = group['x'][0]  # Spatial array
        
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, idx in enumerate(sample_indices):
            if idx >= len(solutions):
                continue
                
            ax = axes[i]
            
            # Plot solution evolution
            u = solutions[idx]  # Shape: (nt, nx)
            alpha_val = alpha_values[idx]
            
            # Plot every 50th time step
            time_steps = range(0, len(t), 50)
            colors = plt.cm.viridis(np.linspace(0, 1, len(time_steps)))
            
            for j, t_idx in enumerate(time_steps):
                ax.plot(x, u[t_idx], color=colors[j], alpha=0.7, linewidth=1.5,
                       label=f't={t[t_idx]:.2f}' if j < 3 else '')
            
            ax.set_title(f'Sample {idx}: α={alpha_val:.3f}')
            ax.set_xlabel('x')
            ax.set_ylabel('u(x,t)')
            ax.grid(True, alpha=0.3)
            if i == 0:
                ax.legend()
            
            # Check for shock formation
            final_grad = np.gradient(u[-1])
            max_grad = np.max(np.abs(final_grad))
            ax.text(0.02, 0.98, f'Max |∇u|={max_grad:.2f}', 
                   transform=ax.transAxes, verticalalignment='top',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.suptitle(f'E_EULER Solutions - {group_name.upper()} Set', y=1.02, fontsize=16)
        plt.savefig(f'euler_solutions_{group_name}.png', dpi=150, bbox_inches='tight')
        plt.show()
        
        # Additional analysis: shock detection
        print(f"\n=== Shock Analysis for {filename} ===")
        for idx in sample_indices:
            if idx >= len(solutions):
                continue
            u = solutions[idx]
            alpha_val = alpha_values[idx]
            
            # Calculate maximum spatial gradient over time
            gradients = np.gradient(u, axis=1)  # Gradient along x for each time
            max_grad_per_time = np.max(np.abs(gradients), axis=1)
            
            # Find shock formation time (when gradient exceeds threshold)
            shock_threshold = 1.0
            shock_times = t[max_grad_per_time > shock_threshold]
            
            print(f"Sample {idx} (α={alpha_val:.3f}):")
            print(f"  Max gradient: {np.max(max_grad_per_time):.3f}")
            print(f"  Shock formation time: {shock_times[0] if len(shock_times) > 0 else 'None'}")
            print(f"  Final max gradient: {max_grad_per_time[-1]:.3f}")

# Analyze train set with small sample size
print("Analyzing E_EULER training data...")
visualize_euler_solutions('/mnt/home/lserrano/MP-Neural-PDE-Solvers/data/E_EULER_train_32.h5')