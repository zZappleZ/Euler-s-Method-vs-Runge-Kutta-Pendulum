"""
Simple Pendulum Simulation: Euler's Method vs RK4 Comparison
============================================================
This script compares Euler's method and the fourth-order Runge-Kutta (RK4) method
for simulating simple pendulum motion, evaluating accuracy, stability, and energy conservation.

Author: JR - Jake Sabchareon
Date: October 2024
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# PHYSICAL PARAMETERS
# =============================================================================

G = 9.81          # Gravitational acceleration (m/s²)
L = 1.0           # Pendulum length (m)
M = 1.0           # Mass (kg) - for energy calculations

# Derived quantities
OMEGA_NATURAL = np.sqrt(G / L)  # Natural angular frequency
PERIOD = 2 * np.pi / OMEGA_NATURAL  # Period for small oscillations

print("=" * 60)
print("PENDULUM SIMULATION PARAMETERS")
print("=" * 60)
print(f"Pendulum Length: {L} m")
print(f"Gravitational Acceleration: {G} m/s²")
print(f"Natural Frequency: {OMEGA_NATURAL:.4f} rad/s")
print(f"Period (small angle): {PERIOD:.4f} s")
print("=" * 60)

# =============================================================================
# ANALYTICAL SOLUTION (Small Angle Approximation)
# =============================================================================

def analytical_solution(t, theta0, omega0=0):
    """
    Analytical solution for small angle approximation.
    Valid for θ₀ < ~15°
    
    θ(t) = θ₀ * cos(ωt) + (ω₀/ω) * sin(ωt)
    
    Parameters:
    -----------
    t : array-like
        Time values
    theta0 : float
        Initial angle (radians)
    omega0 : float
        Initial angular velocity (rad/s)
    
    Returns:
    --------
    theta : array
        Angular position at each time
    omega : array
        Angular velocity at each time
    """
    omega = OMEGA_NATURAL
    theta = theta0 * np.cos(omega * t) + (omega0 / omega) * np.sin(omega * t)
    angular_vel = -theta0 * omega * np.sin(omega * t) + omega0 * np.cos(omega * t)
    
    return theta, angular_vel

# =============================================================================
# NUMERICAL METHODS
# =============================================================================

def pendulum_derivatives(theta, omega):
    """
    Compute derivatives for the pendulum system.
    
    dθ/dt = ω
    dω/dt = -(g/L) * sin(θ)
    
    Parameters:
    -----------
    theta : float
        Current angle (radians)
    omega : float
        Current angular velocity (rad/s)
    
    Returns:
    --------
    dtheta_dt : float
        Rate of change of angle
    domega_dt : float
        Rate of change of angular velocity
    """
    dtheta_dt = omega
    domega_dt = -(G / L) * np.sin(theta)
    return dtheta_dt, domega_dt

def euler_method(theta0, omega0, h, t_max):
    """
    Euler's method for numerical integration.
    
    First-order method: y_{n+1} = y_n + h * f(t_n, y_n)
    
    Parameters:
    -----------
    theta0 : float
        Initial angle (radians)
    omega0 : float
        Initial angular velocity (rad/s)
    h : float
        Time step (s)
    t_max : float
        Total simulation time (s)
    
    Returns:
    --------
    t : array
        Time values
    theta : array
        Angular positions
    omega : array
        Angular velocities
    """
    n_steps = int(t_max / h) + 1
    t = np.linspace(0, t_max, n_steps)
    theta = np.zeros(n_steps)
    omega = np.zeros(n_steps)
    
    # Set initial conditions
    theta[0] = theta0
    omega[0] = omega0
    
    # Euler integration
    for i in range(n_steps - 1):
        dtheta, domega = pendulum_derivatives(theta[i], omega[i])
        theta[i + 1] = theta[i] + h * dtheta
        omega[i + 1] = omega[i] + h * domega
    
    return t, theta, omega

def rk4_method(theta0, omega0, h, t_max):
    """
    Fourth-order Runge-Kutta method for numerical integration.
    
    Uses four slope estimates per step:
    k1 = f(t_n, y_n)
    k2 = f(t_n + h/2, y_n + h*k1/2)
    k3 = f(t_n + h/2, y_n + h*k2/2)
    k4 = f(t_n + h, y_n + h*k3)
    y_{n+1} = y_n + h/6 * (k1 + 2*k2 + 2*k3 + k4)
    
    Parameters:
    -----------
    theta0 : float
        Initial angle (radians)
    omega0 : float
        Initial angular velocity (rad/s)
    h : float
        Time step (s)
    t_max : float
        Total simulation time (s)
    
    Returns:
    --------
    t : array
        Time values
    theta : array
        Angular positions
    omega : array
        Angular velocities
    """
    n_steps = int(t_max / h) + 1
    t = np.linspace(0, t_max, n_steps)
    theta = np.zeros(n_steps)
    omega = np.zeros(n_steps)
    
    # Set initial conditions
    theta[0] = theta0
    omega[0] = omega0
    
    # RK4 integration
    for i in range(n_steps - 1):
        # k1 coefficients
        k1_theta, k1_omega = pendulum_derivatives(theta[i], omega[i])
        
        # k2 coefficients (midpoint using k1)
        k2_theta, k2_omega = pendulum_derivatives(
            theta[i] + 0.5 * h * k1_theta,
            omega[i] + 0.5 * h * k1_omega
        )
        
        # k3 coefficients (midpoint using k2)
        k3_theta, k3_omega = pendulum_derivatives(
            theta[i] + 0.5 * h * k2_theta,
            omega[i] + 0.5 * h * k2_omega
        )
        
        # k4 coefficients (endpoint using k3)
        k4_theta, k4_omega = pendulum_derivatives(
            theta[i] + h * k3_theta,
            omega[i] + h * k3_omega
        )
        
        # Combine weighted average
        theta[i + 1] = theta[i] + (h / 6) * (k1_theta + 2*k2_theta + 2*k3_theta + k4_theta)
        omega[i + 1] = omega[i] + (h / 6) * (k1_omega + 2*k2_omega + 2*k3_omega + k4_omega)
    
    return t, theta, omega

# =============================================================================
# ENERGY CALCULATIONS
# =============================================================================

def calculate_energy(theta, omega, m=M, l=L):
    """
    Calculate total mechanical energy of the pendulum.
    
    E = KE + PE = (1/2) * m * L² * ω² + m * g * L * (1 - cos(θ))
    
    Parameters:
    -----------
    theta : array
        Angular positions (radians)
    omega : array
        Angular velocities (rad/s)
    m : float
        Mass (kg)
    l : float
        Pendulum length (m)
    
    Returns:
    --------
    energy : array
        Total mechanical energy at each time step
    """
    kinetic = 0.5 * m * (l ** 2) * (omega ** 2)
    potential = m * G * l * (1 - np.cos(theta))
    return kinetic + potential

# =============================================================================
# ERROR METRICS
# =============================================================================

def calculate_rmse(numerical, analytical):
    """
    Calculate Root Mean Square Error.
    
    RMSE = sqrt(mean((numerical - analytical)²))
    """
    return np.sqrt(np.mean((numerical - analytical) ** 2))

def calculate_max_error(numerical, analytical):
    """
    Calculate Maximum Absolute Error.
    """
    return np.max(np.abs(numerical - analytical))

def calculate_mae(numerical, analytical):
    """
    Calculate Mean Absolute Error.
    """
    return np.mean(np.abs(numerical - analytical))

# =============================================================================
# FIGURE GENERATION FUNCTIONS
# =============================================================================

def create_output_directory():
    """Create directory for saving figures."""
    import os
    output_dir = 'pendulum_figures'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    return output_dir

def plot_accuracy_comparison(theta0_deg=15, h=0.01, t_max=20):
    """
    Generate Figure 1: Accuracy comparison between methods.
    Shows angular position vs time for both methods vs analytical solution.
    """
    theta0 = np.radians(theta0_deg)
    
    # Run simulations
    t_euler, theta_euler, omega_euler = euler_method(theta0, 0, h, t_max)
    t_rk4, theta_rk4, omega_rk4 = rk4_method(theta0, 0, h, t_max)
    theta_analytical, _ = analytical_solution(t_rk4, theta0)
    
    # Create figure
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Top plot: Full time series
    ax1 = axes[0]
    ax1.plot(t_euler, np.degrees(theta_euler), 'b-', linewidth=1.5, label="Euler's Method", alpha=0.8)
    ax1.plot(t_rk4, np.degrees(theta_rk4), 'g--', linewidth=1.5, label='RK4 Method', alpha=0.8)
    ax1.plot(t_rk4, np.degrees(theta_analytical), 'r:', linewidth=2, label='Analytical Solution')
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Angular Position θ (degrees)', fontsize=12)
    ax1.set_title(f'Figure 1: Accuracy Comparison (θ₀ = {theta0_deg}°, h = {h}s)', fontsize=14)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, t_max)
    
    # Bottom plot: Error over time
    ax2 = axes[1]
    # Interpolate euler to match RK4 time points for fair comparison
    theta_euler_interp = np.interp(t_rk4, t_euler, theta_euler)
    error_euler = np.abs(theta_euler_interp - theta_analytical)
    error_rk4 = np.abs(theta_rk4 - theta_analytical)
    
    ax2.semilogy(t_rk4, np.degrees(error_euler), 'b-', linewidth=1.5, label="Euler Error")
    ax2.semilogy(t_rk4, np.degrees(error_rk4), 'g-', linewidth=1.5, label="RK4 Error")
    ax2.set_xlabel('Time (s)', fontsize=12)
    ax2.set_ylabel('Absolute Error (degrees)', fontsize=12)
    ax2.set_title('Error Magnitude Over Time', fontsize=14)
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, t_max)
    
    plt.tight_layout()
    
    # Save figure
    output_dir = create_output_directory()
    plt.savefig(f'{output_dir}/figure1_accuracy_comparison.png', dpi=150, bbox_inches='tight')
    print(f"Figure 1 saved to {output_dir}/figure1_accuracy_comparison.png")
    
    return fig

def plot_stability_comparison(theta0_deg=30, h=0.1, t_max=20):
    """
    Generate Figure 2: Stability comparison showing Euler instability at large h.
    """
    theta0 = np.radians(theta0_deg)
    
    # Run simulations with larger time step
    t_euler, theta_euler, _ = euler_method(theta0, 0, h, t_max)
    t_rk4, theta_rk4, _ = rk4_method(theta0, 0, h, t_max)
    
    # Create figure with two panels
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left panel: Euler's method
    ax1 = axes[0]
    ax1.plot(t_euler, np.degrees(theta_euler), 'b-', linewidth=1.5)
    ax1.axhline(y=theta0_deg, color='r', linestyle='--', label=f'Initial angle ({theta0_deg}°)')
    ax1.axhline(y=-theta0_deg, color='r', linestyle='--')
    ax1.set_xlabel('Time (s)', fontsize=12)
    ax1.set_ylabel('Angular Position θ (degrees)', fontsize=12)
    ax1.set_title(f"Euler's Method (h = {h}s)\nUNSTABLE - Growing Amplitude", fontsize=12, color='red')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='upper right')
    
    # Right panel: RK4
    ax2 = axes[1]
    ax2.plot(t_rk4, np.degrees(theta_rk4), 'g-', linewidth=1.5)
    ax2.axhline(y=theta0_deg, color='r', linestyle='--', label=f'Initial angle ({theta0_deg}°)')
    ax2.axhline(y=-theta0_deg, color='r', linestyle='--')
    ax2.set_xlabel('Time (s)', fontsize=12)
    ax2.set_ylabel('Angular Position θ (degrees)', fontsize=12)
    ax2.set_title(f"RK4 Method (h = {h}s)\nSTABLE - Bounded Oscillation", fontsize=12, color='green')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right')
    
    fig.suptitle('Figure 2: Stability Comparison', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save figure
    output_dir = create_output_directory()
    plt.savefig(f'{output_dir}/figure2_stability_comparison.png', dpi=150, bbox_inches='tight')
    print(f"Figure 2 saved to {output_dir}/figure2_stability_comparison.png")
    
    return fig

def plot_energy_conservation(theta0_deg=30, h=0.01, t_max=20):
    """
    Generate Figure 3: Energy conservation comparison.
    """
    theta0 = np.radians(theta0_deg)
    
    # Run simulations
    t_euler, theta_euler, omega_euler = euler_method(theta0, 0, h, t_max)
    t_rk4, theta_rk4, omega_rk4 = rk4_method(theta0, 0, h, t_max)
    
    # Calculate energies
    energy_euler = calculate_energy(theta_euler, omega_euler)
    energy_rk4 = calculate_energy(theta_rk4, omega_rk4)
    
    E0_euler = energy_euler[0]
    E0_rk4 = energy_rk4[0]
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Top left: Energy vs time (Euler)
    ax1 = axes[0, 0]
    ax1.plot(t_euler, energy_euler, 'b-', linewidth=1.5)
    ax1.axhline(y=E0_euler, color='r', linestyle='--', label='Initial Energy')
    ax1.set_xlabel('Time (s)', fontsize=11)
    ax1.set_ylabel('Total Energy (J)', fontsize=11)
    ax1.set_title(f"Euler's Method: Energy Drift = +{((energy_euler[-1]/E0_euler - 1)*100):.1f}%", fontsize=12)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Top right: Energy vs time (RK4)
    ax2 = axes[0, 1]
    ax2.plot(t_rk4, energy_rk4, 'g-', linewidth=1.5)
    ax2.axhline(y=E0_rk4, color='r', linestyle='--', label='Initial Energy')
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.set_ylabel('Total Energy (J)', fontsize=11)
    ax2.set_title(f"RK4 Method: Energy Drift = {((energy_rk4[-1]/E0_rk4 - 1)*100):.6f}%", fontsize=12)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Bottom left: Normalized energy comparison
    ax3 = axes[1, 0]
    ax3.plot(t_euler, energy_euler/E0_euler, 'b-', linewidth=1.5, label="Euler")
    ax3.plot(t_rk4, energy_rk4/E0_rk4, 'g-', linewidth=1.5, label="RK4")
    ax3.axhline(y=1.0, color='r', linestyle='--', label='Ideal (E = E₀)')
    ax3.set_xlabel('Time (s)', fontsize=11)
    ax3.set_ylabel('E/E₀ (Normalized)', fontsize=11)
    ax3.set_title('Normalized Energy Comparison', fontsize=12)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Bottom right: Energy drift percentage
    ax4 = axes[1, 1]
    drift_euler = (energy_euler/E0_euler - 1) * 100
    drift_rk4 = (energy_rk4/E0_rk4 - 1) * 100
    ax4.plot(t_euler, drift_euler, 'b-', linewidth=1.5, label="Euler")
    ax4.plot(t_rk4, drift_rk4, 'g-', linewidth=1.5, label="RK4")
    ax4.axhline(y=0, color='r', linestyle='--', label='Ideal (no drift)')
    ax4.set_xlabel('Time (s)', fontsize=11)
    ax4.set_ylabel('Energy Drift (%)', fontsize=11)
    ax4.set_title('Energy Drift Over Time', fontsize=12)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    fig.suptitle(f'Figure 3: Energy Conservation Comparison (θ₀ = {theta0_deg}°, h = {h}s)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save figure
    output_dir = create_output_directory()
    plt.savefig(f'{output_dir}/figure3_energy_conservation.png', dpi=150, bbox_inches='tight')
    print(f"Figure 3 saved to {output_dir}/figure3_energy_conservation.png")
    
    return fig

def plot_convergence_order(theta0_deg=15, t_max=20):
    """
    Generate convergence plot showing order of each method.
    Error vs time step on log-log scale.
    """
    theta0 = np.radians(theta0_deg)
    
    time_steps = [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
    rmse_euler = []
    rmse_rk4 = []
    
    for h in time_steps:
        # Run simulations
        t_euler, theta_euler, _ = euler_method(theta0, 0, h, t_max)
        t_rk4, theta_rk4, _ = rk4_method(theta0, 0, h, t_max)
        
        # Analytical solution
        theta_anal_euler, _ = analytical_solution(t_euler, theta0)
        theta_anal_rk4, _ = analytical_solution(t_rk4, theta0)
        
        # Calculate RMSE
        rmse_euler.append(calculate_rmse(theta_euler, theta_anal_euler))
        rmse_rk4.append(calculate_rmse(theta_rk4, theta_anal_rk4))
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 7))
    
    # Plot on log-log scale
    ax.loglog(time_steps, rmse_euler, 'bo-', linewidth=2, markersize=8, label="Euler's Method")
    ax.loglog(time_steps, rmse_rk4, 'gs-', linewidth=2, markersize=8, label="RK4 Method")
    
    # Add reference lines for orders
    h_ref = np.array([0.001, 0.05])
    # Order 1 reference (Euler)
    order1 = rmse_euler[0] * (h_ref / 0.001)
    ax.loglog(h_ref, order1, 'b--', linewidth=1, alpha=0.5, label='O(h) reference')
    
    # Order 4 reference (RK4)
    order4 = rmse_rk4[0] * (h_ref / 0.001)**4
    ax.loglog(h_ref, order4, 'g--', linewidth=1, alpha=0.5, label='O(h⁴) reference')
    
    ax.set_xlabel('Time Step h (s)', fontsize=12)
    ax.set_ylabel('RMSE (radians)', fontsize=12)
    ax.set_title('Figure 4: Convergence Order Analysis\n(Log-Log Scale)', fontsize=14)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    
    # Save figure
    output_dir = create_output_directory()
    plt.savefig(f'{output_dir}/figure4_convergence_order.png', dpi=150, bbox_inches='tight')
    print(f"Figure 4 saved to {output_dir}/figure4_convergence_order.png")
    
    return fig

def plot_phase_space(theta0_deg=30, h=0.01, t_max=20):
    """
    Generate phase space diagram (θ vs ω).
    """
    theta0 = np.radians(theta0_deg)
    
    # Run simulations
    t_euler, theta_euler, omega_euler = euler_method(theta0, 0, h, t_max)
    t_rk4, theta_rk4, omega_rk4 = rk4_method(theta0, 0, h, t_max)
    
    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Euler phase space
    ax1 = axes[0]
    ax1.plot(np.degrees(theta_euler), omega_euler, 'b-', linewidth=0.5, alpha=0.7)
    ax1.set_xlabel('θ (degrees)', fontsize=11)
    ax1.set_ylabel('ω (rad/s)', fontsize=11)
    ax1.set_title(f"Euler's Method\nSpiral outward = Energy gain", fontsize=12)
    ax1.grid(True, alpha=0.3)
    ax1.set_aspect('equal', adjustable='box')
    
    # RK4 phase space
    ax2 = axes[1]
    ax2.plot(np.degrees(theta_rk4), omega_rk4, 'g-', linewidth=0.5, alpha=0.7)
    ax2.set_xlabel('θ (degrees)', fontsize=11)
    ax2.set_ylabel('ω (rad/s)', fontsize=11)
    ax2.set_title(f"RK4 Method\nClosed orbit = Energy conserved", fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.set_aspect('equal', adjustable='box')
    
    fig.suptitle(f'Figure 5: Phase Space Diagrams (θ₀ = {theta0_deg}°, h = {h}s)', 
                 fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    # Save figure
    output_dir = create_output_directory()
    plt.savefig(f'{output_dir}/figure5_phase_space.png', dpi=150, bbox_inches='tight')
    print(f"Figure 5 saved to {output_dir}/figure5_phase_space.png")
    
    return fig

# =============================================================================
# DATA TABLE GENERATION
# =============================================================================

def generate_accuracy_table(theta0_deg=15, t_max=20):
    """
    Generate Table 2: RMSE comparison for different time steps.
    """
    theta0 = np.radians(theta0_deg)
    
    time_steps = [0.001, 0.005, 0.01, 0.05, 0.1]
    
    print("\n" + "=" * 70)
    print("TABLE 2: ACCURACY COMPARISON (RMSE)")
    print("=" * 70)
    print(f"{'Time Step (s)':<15} {'Euler RMSE':<18} {'RK4 RMSE':<18} {'Ratio':<12}")
    print("-" * 70)
    
    results = []
    for h in time_steps:
        # Run simulations
        t_euler, theta_euler, _ = euler_method(theta0, 0, h, t_max)
        t_rk4, theta_rk4, _ = rk4_method(theta0, 0, h, t_max)
        
        # Analytical solution
        theta_anal_euler, _ = analytical_solution(t_euler, theta0)
        theta_anal_rk4, _ = analytical_solution(t_rk4, theta0)
        
        # Calculate RMSE
        rmse_e = calculate_rmse(theta_euler, theta_anal_euler)
        rmse_r = calculate_rmse(theta_rk4, theta_anal_rk4)
        ratio = rmse_e / rmse_r
        
        results.append({
            'h': h,
            'euler_rmse': rmse_e,
            'rk4_rmse': rmse_r,
            'ratio': ratio
        })
        
        print(f"{h:<15.4f} {rmse_e:<18.6e} {rmse_r:<18.6e} {ratio:<12.1f}")
    
    print("=" * 70)
    return results

def generate_energy_table(theta0_deg=30, t_max=20):
    """
    Generate Table 3: Energy conservation comparison.
    """
    theta0 = np.radians(theta0_deg)
    n_periods = t_max / PERIOD
    
    print("\n" + "=" * 70)
    print("TABLE 3: ENERGY CONSERVATION COMPARISON")
    print("=" * 70)
    print(f"Initial angle: {theta0_deg}°, Simulation time: {t_max}s (~{n_periods:.1f} periods)")
    print("-" * 70)
    print(f"{'Method':<20} {'Final Drift (%)':<18} {'Drift/Period (%)':<18}")
    print("-" * 70)
    
    configs = [
        ("Euler (h=0.01s)", 0.01),
        ("RK4 (h=0.01s)", 0.01),
        ("Euler (h=0.001s)", 0.001),
        ("RK4 (h=0.001s)", 0.001)
    ]
    
    results = []
    for name, h in configs:
        if "Euler" in name:
            t, theta, omega = euler_method(theta0, 0, h, t_max)
        else:
            t, theta, omega = rk4_method(theta0, 0, h, t_max)
        
        energy = calculate_energy(theta, omega)
        E0 = energy[0]
        Ef = energy[-1]
        drift = (Ef / E0 - 1) * 100
        drift_per_period = drift / n_periods
        
        results.append({
            'name': name,
            'h': h,
            'drift': drift,
            'drift_per_period': drift_per_period
        })
        
        print(f"{name:<20} {drift:<18.4f} {drift_per_period:<18.6f}")
    
    print("=" * 70)
    return results

def find_stability_limits(theta0_deg=30):
    """
    Find the maximum stable time step for each method.
    """
    theta0 = np.radians(theta0_deg)
    
    print("\n" + "=" * 60)
    print("STABILITY ANALYSIS")
    print("=" * 60)
    
    # Test Euler
    print("\nEuler's Method:")
    for h in [0.01, 0.02, 0.05, 0.1, 0.15, 0.2]:
        t, theta, _ = euler_method(theta0, 0, h, 5)
        max_amp = np.max(np.abs(theta))
        status = "STABLE" if max_amp < 2*theta0 else "UNSTABLE"
        print(f"  h = {h}s: Max amplitude = {np.degrees(max_amp):.1f}° - {status}")
    
    # Test RK4
    print("\nRK4 Method:")
    for h in [0.1, 0.15, 0.2, 0.25, 0.3, 0.5]:
        t, theta, _ = rk4_method(theta0, 0, h, 5)
        max_amp = np.max(np.abs(theta))
        status = "STABLE" if max_amp < 2*theta0 else "UNSTABLE"
        print(f"  h = {h}s: Max amplitude = {np.degrees(max_amp):.1f}° - {status}")
    
    print("=" * 60)

def generate_large_angle_comparison():
    """
    Compare methods for different initial angles.
    """
    print("\n" + "=" * 70)
    print("LARGE ANGLE COMPARISON")
    print("=" * 70)
    print(f"{'Initial Angle':<15} {'Euler Energy Drift (%)':<25} {'RK4 Energy Drift (%)':<25}")
    print("-" * 70)
    
    angles = [15, 30, 45, 60, 90]
    h = 0.01
    t_max = 20
    
    for angle in angles:
        theta0 = np.radians(angle)
        
        # Euler
        t, theta_e, omega_e = euler_method(theta0, 0, h, t_max)
        energy_e = calculate_energy(theta_e, omega_e)
        drift_e = (energy_e[-1]/energy_e[0] - 1) * 100
        
        # RK4
        t, theta_r, omega_r = rk4_method(theta0, 0, h, t_max)
        energy_r = calculate_energy(theta_r, omega_r)
        drift_r = (energy_r[-1]/energy_r[0] - 1) * 100
        
        print(f"{angle}°{'':<12} {drift_e:<25.2f} {drift_r:<25.6f}")
    
    print("=" * 70)

# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    """
    Main function to run all simulations and generate figures.
    """
    print("\n" + "=" * 60)
    print("RUNNING PENDULUM SIMULATION EXPERIMENTS")
    print("=" * 60)
    
    # Generate all figures
    print("\n--- Generating Figures ---")
    
    print("\n1. Generating accuracy comparison figure...")
    plot_accuracy_comparison(theta0_deg=15, h=0.01, t_max=20)
    
    print("\n2. Generating stability comparison figure...")
    plot_stability_comparison(theta0_deg=30, h=0.1, t_max=20)
    
    print("\n3. Generating energy conservation figure...")
    plot_energy_conservation(theta0_deg=30, h=0.01, t_max=20)
    
    print("\n4. Generating convergence order figure...")
    plot_convergence_order(theta0_deg=15, t_max=20)
    
    print("\n5. Generating phase space figure...")
    plot_phase_space(theta0_deg=30, h=0.01, t_max=20)
    
    # Generate all tables
    print("\n--- Generating Data Tables ---")
    
    accuracy_results = generate_accuracy_table(theta0_deg=15, t_max=20)
    energy_results = generate_energy_table(theta0_deg=30, t_max=20)
    find_stability_limits(theta0_deg=30)
    generate_large_angle_comparison()
    
    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)
    print("\nAll figures saved to 'pendulum_figures' directory")
    print("Use the generated data to fill in your tables.")
    
    plt.show()

if __name__ == "__main__":
    main()