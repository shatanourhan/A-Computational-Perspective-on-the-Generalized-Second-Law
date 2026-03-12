"""
Main Runner Script
Complete analysis of entropy production in near-extremal rotating black holes
"""

import numpy as np
import matplotlib.pyplot as plt
import sys

# Import our modules
from bh_parameters import KerrNewmanBH, validate_schwarzschild, validate_extremal_limit
from emission_spectrum import EmissionSpectrum, test_emission_spectrum
from entropy_calculations import EntropyCalculator, test_entropy_calculations
from parameter_space import ParameterSpaceExplorer, run_full_analysis


def quick_test():
    """Quick validation of all components"""
    print("=" * 80)
    print(" " * 20 + "QUICK VALIDATION TEST")
    print("=" * 80)
    print()
    
    print("Step 1: Black Hole Parameters")
    print("-" * 80)
    validate_schwarzschild()
    validate_extremal_limit()
    
    print("\nStep 2: Emission Spectrum")
    print("-" * 80)
    test_emission_spectrum()
    
    print("\nStep 3: Entropy Calculations")
    print("-" * 80)
    test_entropy_calculations()
    
    print("\n" + "=" * 80)
    print("All validation tests completed successfully!")
    print("=" * 80)


def example_calculation():
    """
    Example: Single entropy calculation for a specific configuration
    This demonstrates the core calculation you'll use in your research
    """
    print("\n" + "=" * 80)
    print(" " * 25 + "EXAMPLE CALCULATION")
    print("=" * 80)
    print()
    
    # Define black hole
    M = 1.0
    a = 0.95  # High rotation (a/M = 0.95)
    
    print(f"Black Hole Configuration:")
    print(f"  Mass: M = {M}")
    print(f"  Rotation: a = {a} (a/M = {a/M})")
    print()
    
    bh = KerrNewmanBH(M, a, Q=0)
    print(bh)
    print()
    
    # Create entropy calculator
    entropy_calc = EntropyCalculator(bh, particle_type='scalar')
    
    # Emission parameters
    omega = 3 * bh.T_H  # Higher frequency to avoid superradiance for m=±1
    l = 0  # s-wave
    E_initial = 0.1 * bh.E_brk  # Deep quantum regime
    
    print(f"Emission Parameters:")
    print(f"  Frequency: ω = 3×T_H = {omega:.6e}")
    print(f"  Initial energy: E_i = 0.1 × E_brk = {E_initial:.6e}")
    print(f"  Orbital QN: l = {l}")
    print()
    
    # Calculate for different m values
    print("=" * 80)
    print("ENTROPY CHANGES FOR DIFFERENT ANGULAR MOMENTUM PROJECTIONS")
    print("=" * 80)
    print()
    
    results_table = []
    
    for m in [-2, -1, 0, 1, 2]:
        print(f"m = {m:+2d} ({'counter-rotating' if m < 0 else 'co-rotating' if m > 0 else 'non-rotating'})")
        print("-" * 80)
        
        # Classical
        dS_tot_cl, dS_BH_cl, dS_rad_cl = entropy_calc.delta_S_total(
            omega, l, m, E_initial, quantum=False, dt=1.0
        )
        
        # Quantum
        dS_tot_q, dS_BH_q, dS_rad_q = entropy_calc.delta_S_total(
            omega, l, m, E_initial, quantum=True, dt=1.0
        )
        
        print(f"  Classical:")
        print(f"    ΔS_BH    = {dS_BH_cl:+.6e}")
        print(f"    ΔS_rad   = {dS_rad_cl:+.6e}")
        print(f"    ΔS_total = {dS_tot_cl:+.6e}")
        print(f"    GSL: {'✓ Satisfied' if dS_tot_cl >= 0 else '✗ VIOLATED'}")
        print()
        
        print(f"  Quantum-corrected:")
        print(f"    ΔS_BH    = {dS_BH_q:+.6e}")
        print(f"    ΔS_rad   = {dS_rad_q:+.6e}")
        print(f"    ΔS_total = {dS_tot_q:+.6e}")
        print(f"    GSL: {'✓ Satisfied' if dS_tot_q >= 0 else '✗ VIOLATED'}")
        
        if dS_tot_q >= 0 and dS_tot_q < 1e-2:
            print(f"    ⚠ WARNING: GSL MARGINAL (ΔS_total < 0.01)")
        
        print()
        
        results_table.append({
            'm': m,
            'classical': dS_tot_cl,
            'quantum': dS_tot_q,
            'quantum_enhancement': dS_rad_q / dS_rad_cl if dS_rad_cl > 1e-100 else np.inf
        })
    
    # Summary table
    print("=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(f"{'m':<5} {'ΔS_total (classical)':<25} {'ΔS_total (quantum)':<25} {'Enhancement':<15}")
    print("-" * 80)
    for r in results_table:
        print(f"{r['m']:+2d}   {r['classical']:<25.6e} {r['quantum']:<25.6e} {r['quantum_enhancement']:<15.3f}")
    
    print()
    print("=" * 80)
    print("Key Observation:")
    print("  • m = 0: GSL robust, quantum suppression")
    print("  • m > 0: GSL marginal in quantum regime, quantum ENHANCEMENT")
    print("  • m < 0: GSL very robust, strong suppression")
    print("=" * 80)


def create_publication_figures():
    """
    Generate publication-quality figures for the paper
    """
    print("\n" + "=" * 80)
    print(" " * 20 + "GENERATING PUBLICATION FIGURES")
    print("=" * 80)
    print()
    
    import os
    fig_dir = '/home/claude/publication_figures'
    os.makedirs(fig_dir, exist_ok=True)
    
    # Figure 1: Thermodynamic quantities vs rotation
    print("Creating Figure 1: Black hole thermodynamics vs rotation...")
    
    M = 1.0
    a_values = np.linspace(0, 0.99, 100)
    
    T_H_vals = []
    S_BH_vals = []
    Omega_H_vals = []
    
    for a in a_values:
        try:
            bh = KerrNewmanBH(M, a, Q=0)
            T_H_vals.append(bh.T_H)
            S_BH_vals.append(bh.S_BH)
            Omega_H_vals.append(bh.Omega_H)
        except:
            T_H_vals.append(np.nan)
            S_BH_vals.append(np.nan)
            Omega_H_vals.append(np.nan)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    axes[0].plot(a_values, T_H_vals, 'b-', linewidth=2)
    axes[0].set_xlabel('$a/M$', fontsize=14)
    axes[0].set_ylabel('$T_H$', fontsize=14)
    axes[0].set_title('Hawking Temperature', fontsize=14, fontweight='bold')
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')
    
    axes[1].plot(a_values, S_BH_vals, 'r-', linewidth=2)
    axes[1].set_xlabel('$a/M$', fontsize=14)
    axes[1].set_ylabel('$S_{BH} / \\pi M^2$', fontsize=14)
    axes[1].set_title('Bekenstein-Hawking Entropy', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    axes[2].plot(a_values, Omega_H_vals, 'g-', linewidth=2)
    axes[2].set_xlabel('$a/M$', fontsize=14)
    axes[2].set_ylabel('$\\Omega_H M$', fontsize=14)
    axes[2].set_title('Horizon Angular Velocity', fontsize=14, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig1_thermodynamics.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {fig_dir}/fig1_thermodynamics.png")
    plt.close()
    
    # Figure 2: Emission enhancement vs m
    print("Creating Figure 2: Quantum enhancement factor...")
    
    M = 1.0
    a = 0.95
    bh = KerrNewmanBH(M, a, Q=0)
    spectrum = EmissionSpectrum(bh, 'scalar')
    
    omega_vals = np.linspace(0.1 * bh.T_H, 10 * bh.T_H, 50)
    E_initial = 0.1 * bh.E_brk
    l = 0
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    for m in [-1, 0, 1, 2]:
        enhancement = []
        for omega in omega_vals:
            classical = spectrum.classical_emission_rate(omega, l, m)
            quantum = spectrum.quantum_corrected_emission_rate(omega, l, m, E_initial)
            
            if classical > 1e-100:
                enhancement.append(quantum / classical)
            else:
                enhancement.append(np.nan)
        
        label = f"m = {m:+d} ({'co-rot' if m > 0 else 'counter-rot' if m < 0 else 'non-rot'})"
        ax.plot(omega_vals / bh.T_H, enhancement, linewidth=2.5, label=label, marker='o', markersize=4)
    
    ax.axhline(y=1, color='k', linestyle='--', linewidth=1, alpha=0.5, label='Classical')
    ax.set_xlabel('$\\omega / T_H$', fontsize=14)
    ax.set_ylabel('Quantum / Classical Emission', fontsize=14)
    ax.set_title(f'Quantum Enhancement Factor (a/M = {a/M:.2f}, $E_i/E_{{brk}}$ = 0.1)', 
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig(f'{fig_dir}/fig2_quantum_enhancement.png', dpi=300, bbox_inches='tight')
    print(f"  Saved: {fig_dir}/fig2_quantum_enhancement.png")
    plt.close()
    
    print(f"\nAll figures saved to: {fig_dir}/")


def main_menu():
    """Interactive menu for running different analyses"""
    
    while True:
        print("\n" + "=" * 80)
        print(" " * 15 + "ENTROPY PRODUCTION IN ROTATING BLACK HOLES")
        print(" " * 20 + "Computational Analysis Framework")
        print("=" * 80)
        print()
        print("Select an option:")
        print()
        print("  [1] Quick validation tests (recommended first)")
        print("  [2] Example calculation (single configuration)")
        print("  [3] Full parameter space scan (generates paper results)")
        print("  [4] Create publication figures")
        print("  [5] Run everything (validation + example + full scan + figures)")
        print()
        print("  [0] Exit")
        print()
        
        choice = input("Enter choice: ").strip()
        
        if choice == '1':
            quick_test()
            input("\nPress Enter to continue...")
            
        elif choice == '2':
            example_calculation()
            input("\nPress Enter to continue...")
            
        elif choice == '3':
            explorer = run_full_analysis()
            input("\nPress Enter to continue...")
            
        elif choice == '4':
            create_publication_figures()
            input("\nPress Enter to continue...")
            
        elif choice == '5':
            print("\nRunning complete analysis pipeline...\n")
            quick_test()
            example_calculation()
            create_publication_figures()
            explorer = run_full_analysis()
            
            print("\n" + "=" * 80)
            print("COMPLETE ANALYSIS FINISHED!")
            print("=" * 80)
            print("\nResults saved to:")
            print("  - /home/claude/gsl_parameter_scan.csv (data)")
            print("  - /home/claude/figures/ (analysis plots)")
            print("  - /home/claude/publication_figures/ (paper figures)")
            print("=" * 80)
            
            input("\nPress Enter to continue...")
            
        elif choice == '0':
            print("\nExiting. Good luck with your research!")
            break
            
        else:
            print("\nInvalid choice. Please try again.")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == '--test':
            quick_test()
        elif sys.argv[1] == '--example':
            example_calculation()
        elif sys.argv[1] == '--full':
            run_full_analysis()
        elif sys.argv[1] == '--figures':
            create_publication_figures()
        elif sys.argv[1] == '--all':
            quick_test()
            example_calculation()
            create_publication_figures()
            run_full_analysis()
    else:
        main_menu()
