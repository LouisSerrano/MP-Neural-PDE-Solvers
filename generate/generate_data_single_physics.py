import argparse
import os
import sys
import time
import math
import numpy as np
import torch
import h5py
import random
from scipy.integrate import solve_ivp
from copy import copy
from typing import Callable, Tuple
from datetime import datetime
from equations.PDEs import PDE, CE
from temporal.solvers import *


def check_files(experiment: str, modes: dict, alpha: float, beta: float, gamma: float) -> None:
    """
    Check if data files exist and replace them if wanted.
    Args:
        experiment (str): experiment name (e.g., 'Heat', 'Euler', 'Dispersion')
        modes (dict): mode ([train, valid, test]), replace, num_samples, training suffix
        alpha (float): advection coefficient
        beta (float): diffusion coefficient
        gamma (float): dispersion coefficient
    Returns:
            None
    """
    for mode, replace, num_samples in modes:
        save_name = "data/" + "_".join(["OP", experiment, mode])
        # Add coefficients to filename
        save_name = save_name + f"_alpha{alpha}_beta{beta}_gamma{gamma}"
        if mode == "train":
            save_name = save_name + "_" + str(num_samples)
        if (replace == True):
            if os.path.exists(f'{save_name}.h5'):
                os.remove(f'{save_name}.h5')
                print(f'File {save_name}.h5 is deleted.')
            else:
                print(f'No file {save_name}.h5 exists yet.')
        else:
            print(f'File {save_name}.h5 is kept.')


def check_directory() -> None:
    """
    Check if data and log directories exist, and create otherwise
    Args:
    Returns:
        None
    """
    if os.path.exists(f'data'):
        print(f'Data directory exists and will be written to.')
    else:
        os.mkdir(f'data')
        print(f'Data directory created.')
    if not os.path.exists(f'data/log'):
        os.mkdir(f'data/log')


def initial_conditions(A: torch.Tensor,
                       omega: torch.Tensor,
                       phi: torch.Tensor,
                       l: torch.Tensor,
                       pde: PDE) -> Callable[[torch.Tensor, torch.Tensor], torch.Tensor]:
    """
    Return initial conditions for single physics equation based on initial parameters
    Args:
        A (torch.Tensor): amplitude of different sine waves
        omega (torch.Tensor): time-dependent frequency
        phi (torch.Tensor): phase shift of different sine waves
        l (torch.Tensor): frequency of sine waves
        pde (PDE): PDE object containing domain length L
    Returns:
        Callable[[torch.Tensor], torch.Tensor]: function which initializes for chosen set of parameters
    """
    def fnc(x, t=0):
        u = torch.sum(A * torch.sin(omega*t + (2 * np.pi * l * x / pde.L) + phi), -1)
        return u
    return fnc


def params(pde: PDE,
           batch_size: int,
           device: torch.cuda.device="cpu",) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Get initial parameters for single physics equation
    Args:
        pde (PDE): PDE at hand
        batch_size (int): batch size
        device (torch.cuda.device): device (cpu/gpu)
    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]: A, omega, phi, l
    """
    A = torch.rand(batch_size, 1, pde.N) - 0.5
    omega = 0.8 * (torch.rand(batch_size, 1, pde.N) - 0.5)
    phi = 2.0 * np.pi * torch.rand(batch_size, 1, pde.N)
    l = torch.randint(pde.lmin, pde.lmax, (batch_size, 1, pde.N))
    return A.to(device), omega.to(device), phi.to(device), l.to(device)


def generate_single_physics_trajectories(experiment: str,
                                        physics_type: str,
                                        pde: CE,
                                        mode: str,
                                        num_samples: int,
                                        batch_size: int,
                                        alpha: float,
                                        beta: float,
                                        gamma: float,
                                        device: torch.cuda.device="cpu") -> None:
    """
    Generate data trajectories for single physics using LPSDA-style format
    Args:
        experiment (str): experiment string (e.g., 'Heat', 'Euler', 'Dispersion')
        physics_type (str): type of physics ('heat', 'euler', 'dispersion')
        pde (CE): combined equation PDE object
        mode (str): train, valid, test
        num_samples (int): number of trajectories to solve
        batch_size (int): batch size for processing
        alpha (float): advection coefficient
        beta (float): diffusion coefficient  
        gamma (float): dispersion coefficient
        device (torch.cuda.device): device (cpu/gpu)
    Returns:
        None
    """
    print(f'Device: {device}')
    num_batches = num_samples // batch_size

    print(f'Physics: {physics_type}')
    print(f'Mode: {mode}')
    print(f'Number of samples: {num_samples}')
    print(f'Batch size: {batch_size}')
    print(f'Number of batches: {num_batches}')
    print(f'Coefficients: α={alpha}, β={beta}, γ={gamma}')

    sys.stdout.flush()

    # Create save file in LPSDA format with coefficients
    save_name = "data/" + "_".join(["OP", experiment, mode])
    # Add coefficients to filename
    save_name = save_name + f"_alpha{alpha}_beta{beta}_gamma{gamma}"
    if mode == "train":
        save_name = save_name + "_" + str(num_samples)
    h5f = h5py.File("".join([save_name, '.h5']), 'a')
    dataset = h5f.create_group(mode)

    # Store experiment metadata
    dataset.attrs['physics_type'] = physics_type
    dataset.attrs['alpha'] = alpha
    dataset.attrs['beta'] = beta
    dataset.attrs['gamma'] = gamma
    dataset.attrs['experiment_name'] = experiment
    dataset.attrs['generation_timestamp'] = str(datetime.now())

    nt = pde.grid_size[0]
    nx = pde.grid_size[1]

    # Create datasets in LPSDA format
    h5f_u = dataset.create_dataset(f'pde_{nt}-{nx}', (num_samples, nt, nx), dtype=float)
    h5f_x = dataset.create_dataset('x', (num_samples, nx), dtype=float)
    h5f_t = dataset.create_dataset('t', (num_samples, nt), dtype=float)
    h5f_dx = dataset.create_dataset('dx', (num_samples,), dtype=float)
    h5f_dt = dataset.create_dataset('dt', (num_samples,), dtype=float)
    
    # Store physics parameters
    h5f_alpha = dataset.create_dataset('alpha', (num_samples, ), dtype=float)
    h5f_beta = dataset.create_dataset('beta', (num_samples, ), dtype=float)
    h5f_gamma = dataset.create_dataset('gamma', (num_samples, ), dtype=float)
    
    # Store initial condition parameters
    N_waves = pde.N
    h5f_A = dataset.create_dataset('A', (num_samples, N_waves), dtype=float)
    h5f_omega = dataset.create_dataset('omega', (num_samples, N_waves), dtype=float)
    h5f_phi = dataset.create_dataset('phi', (num_samples, N_waves), dtype=float)
    h5f_l = dataset.create_dataset('l', (num_samples, N_waves), dtype=int)

    # Create coordinate arrays
    t = torch.linspace(pde.tmin, pde.tmax, pde.grid_size[0]).to(device)
    x = torch.linspace(0, pde.L, pde.grid_size[1]).to(device)

    for idx in range(num_batches):
        # Get initial condition parameters
        A, omega, phi, l = params(pde, batch_size, device=device)

        # Set fixed physics parameters for single physics
        pde.alpha = torch.tensor([[alpha]]).to(device)
        pde.beta = torch.tensor([[beta]]).to(device)
        pde.gamma = torch.tensor([[gamma]]).to(device)
        pde.force = None  # No forcing terms for pure physics

        # Get initial condition
        u0 = initial_conditions(A, omega, phi, l, pde)(x[:, None], t=0)
        
        # Use WENO reconstruction for spatial method
        spatial_method = pde.WENO_reconstruction

        # Solve trajectory
        torch.cuda.synchronize()
        t1 = time.time()
        solver = Solver(RKSolver(Dopri45(), device=device), spatial_method)
        sol = solver.solve(x0=u0[:, None].to(device), times=t[None, :].to(device))
        torch.cuda.synchronize()
        t2 = time.time()
        print(f'Batch {idx+1}/{num_batches}: {t2 - t1:.4f}s')

        # Save solution in LPSDA format
        h5f_u[idx * batch_size:(idx + 1) * batch_size, :, :] = \
            sol.cpu().reshape(batch_size, pde.grid_size[0], -1)
        
        # Save coordinate information
        h5f_x[idx * batch_size:(idx + 1) * batch_size, :] = x.cpu().numpy()
        h5f_t[idx * batch_size:(idx + 1) * batch_size, :] = t.cpu().numpy()
        h5f_dx[idx * batch_size:(idx + 1) * batch_size] = pde.L / pde.grid_size[1]
        h5f_dt[idx * batch_size:(idx + 1) * batch_size] = (pde.tmax - pde.tmin) / (pde.grid_size[0] - 1)

        # Save physics parameters
        h5f_alpha[idx * batch_size:(idx + 1) * batch_size] = alpha
        h5f_beta[idx * batch_size:(idx + 1) * batch_size] = beta
        h5f_gamma[idx * batch_size:(idx + 1) * batch_size] = gamma
        
        # Save initial condition parameters
        h5f_A[idx * batch_size:(idx + 1) * batch_size] = A.detach().cpu().squeeze(1)
        h5f_omega[idx * batch_size:(idx + 1) * batch_size] = omega.detach().cpu().squeeze(1)
        h5f_phi[idx * batch_size:(idx + 1) * batch_size] = phi.detach().cpu().squeeze(1)
        h5f_l[idx * batch_size:(idx + 1) * batch_size] = l.detach().cpu().squeeze(1)

        print("Solved indices: {:d} : {:d}".format(idx * batch_size, (idx + 1) * batch_size - 1))
        print("Solved batches: {:d} of {:d}".format(idx + 1, num_batches))

        sys.stdout.flush()

    print()
    print("Data saved")
    print()
    h5f.close()


def generate_single_physics_data(experiment: str,
                               physics_type: str,
                               starting_time: float = 0.0,
                               end_time: float = 4.0,
                               num_samples_train: int = 2 ** 5,
                               num_samples_valid: int = 2 ** 5,
                               num_samples_test: int = 2 ** 5,
                               batch_size: int = 4,
                               device: torch.cuda.device="cpu",
                               alpha: float = 0.0,
                               beta: float = 0.0,
                               gamma: float = 0.0) -> None:
    """
    Generate data for single physics experiments in LPSDA format
    Args:
        experiment (str): experiment name (e.g., 'Heat', 'Euler', 'Dispersion')
        physics_type (str): type of physics ('heat', 'euler', 'dispersion')
        starting_time (float): start of trajectory
        end_time (float): end of trajectory
        num_samples_train (int): training samples
        num_samples_valid (int): validation samples
        num_samples_test (int): test samples
        batch_size (int): batch size
        device (torch.cuda.device): device (cpu/gpu)
        alpha (float): advection coefficient
        beta (float): diffusion coefficient
        gamma (float): dispersion coefficient
    Returns:
        None
    """
    print(f'Generating single physics data for {experiment}')
    print(f'Physics type: {physics_type}')
    print(f'Coefficients: α={alpha}, β={beta}, γ={gamma}')
    
    # Single resolution similar to original generate_data.py
    nt = 250
    nx = 256

    dateTimeObj = datetime.now()
    timestring = f'{dateTimeObj.date().month}{dateTimeObj.date().day}{dateTimeObj.time().hour}{dateTimeObj.time().minute}'
    if args.log:
        logfile = f'data/log/{experiment}_time{timestring}.csv'
        print(f'Writing to log file {logfile}')
        sys.stdout = open(logfile, 'w')

    # Create PDE instance
    pde = CE(starting_time, end_time, (nt, nx), device=device)

    # Check if train, valid and test files already exist and replace if wanted
    replace = True
    files = {("train", replace, num_samples_train),
             ("valid", replace, num_samples_valid),
             ("test", replace, num_samples_test)}
    check_files(experiment, files, alpha, beta, gamma)

    for mode, _, num_samples in files:
        generate_single_physics_trajectories(experiment=experiment,
                                            physics_type=physics_type,
                                            pde=pde,
                                            mode=mode,
                                            num_samples=num_samples,
                                            batch_size=batch_size,
                                            alpha=alpha,
                                            beta=beta,
                                            gamma=gamma,
                                            device=device)


def main(args):
    """
    Main method for single physics data generation.
    """
    check_directory()

    if args.experiment == 'Heat':
        # Pure diffusion/heat equation: α=0, β>0, γ=0
        generate_single_physics_data(experiment=args.experiment,
                                   physics_type='heat',
                                   starting_time=0.0,
                                   end_time=4.0,
                                   num_samples_train=args.train_samples,
                                   num_samples_valid=args.valid_samples,
                                   num_samples_test=args.test_samples,
                                   batch_size=args.batch_size,
                                   device=args.device,
                                   alpha=0.0,
                                   beta=args.beta if args.beta > 0 else 0.2,
                                   gamma=0.0)

    elif args.experiment == 'Euler':
        # Pure advection/Euler equation: α>0, β=0, γ=0
        generate_single_physics_data(experiment=args.experiment,
                                   physics_type='euler',
                                   starting_time=0.0,
                                   end_time=4.0,
                                   num_samples_train=args.train_samples,
                                   num_samples_valid=args.valid_samples,
                                   num_samples_test=args.test_samples,
                                   batch_size=args.batch_size,
                                   device=args.device,
                                   alpha=args.alpha if args.alpha > 0 else 1.5,
                                   beta=0.0,
                                   gamma=0.0)

    elif args.experiment == 'Dispersion':
        # Pure dispersion/KdV equation: α=0, β=0, γ>0
        generate_single_physics_data(experiment=args.experiment,
                                   physics_type='dispersion',
                                   starting_time=0.0,
                                   end_time=4.0,
                                   num_samples_train=args.train_samples,
                                   num_samples_valid=args.valid_samples,
                                   num_samples_test=args.test_samples,
                                   batch_size=args.batch_size,
                                   device=args.device,
                                   alpha=0.0,
                                   beta=0.0,
                                   gamma=args.gamma if args.gamma > 0 else 0.5)

    else:
        raise Exception(f"Unknown experiment: {args.experiment}. Choose from ['Heat', 'Euler', 'Dispersion']")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Generating single physics PDE data in LPSDA format')
    parser.add_argument('--experiment', type=str, default='Heat',
                        help='Physics type: [Heat, Euler, Dispersion]')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Used device')
    parser.add_argument('--train_samples', type=int, default=2 ** 5,
                        help='Samples in the training dataset')
    parser.add_argument('--valid_samples', type=int, default=2 ** 5,
                        help='Samples in the validation dataset')
    parser.add_argument('--test_samples', type=int, default=2 ** 5,
                        help='Samples in the test dataset')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size used for creating training, val, and test dataset')
    parser.add_argument('--alpha', type=float, default=0.0,
                        help='Advection coefficient (only used for Euler experiment)')
    parser.add_argument('--beta', type=float, default=0.0,
                        help='Diffusion coefficient (only used for Heat experiment)')
    parser.add_argument('--gamma', type=float, default=0.0,
                        help='Dispersion coefficient (only used for Dispersion experiment)')
    parser.add_argument('--log', type=eval, default=False,
                        help='pip the output to log file')

    args = parser.parse_args()
    main(args)