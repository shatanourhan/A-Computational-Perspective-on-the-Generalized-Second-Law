"""
Parameter Space Exploration Module
Systematic study of GSL across black hole parameter space
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import pandas as pd

from bh_parameters import KerrNewmanBH
from entropy_calculations import EntropyCalculator


class ParameterSpaceExplorer:
    """
    Explores parameter space to map GSL satisfaction
    """
    
    def __init__(self):
        self.results = []
        
    def scan_parameter_space(self, 
                            a_over_M_values=[0.7, 0.9, 0.95, 0.99],
                            E_over_Ebrk_values=np.logspace(-2, 2, 20),
                            m_values=[-2, -1, 0, 1, 2],
                            l_values=[0],
                            M=1.0,
                            quantum=True,
                            dt=1.0):
        """
        Systematic parameter space scan
        
        Parameters:
        -----------
        a_over_M_values : list
            Rotation parameter ratios
        E_over_Ebrk_values : array
            Initial energy ratios
        m_values : list
            Azimuthal quantum numbers
        l_values : list
            Orbital angular momentum values
        M : float
            Black hole mass
        quantum : bool
            Include quantum corrections
        dt : float
            Time interval
        """
        total_runs = (len(a_over_M_values) * len(E_over_Ebrk_values) * 
                     len(m_values) * len(l_values))
        
        print(f"Starting parameter space scan: {total_runs} total configurations")
        print("=" * 70)
        
        run_count = 0
        
        for a_ratio in a_over_M_values:
            a = a_ratio * M
            
            try:
                bh = KerrNewmanBH(M, a, Q=0)
            except ValueError:
                print(f"Skipping a/M={a_ratio:.2f} (naked singularity)")
                continue
            
            entropy_calc = EntropyCalculator(bh, 'scalar')
            
            for m in m_values:
                for l in l_values:
                    for E_ratio in E_over_Ebrk_values:
                        run_count += 1
                        
                        E_initial = E_ratio * bh.E_brk
                        omega = bh.T_H  # Characteristic frequency
                        
                        # Compute entropy changes
                        dS_tot, dS_BH, dS_rad = entropy_calc.delta_S_total(
                            omega, l, m, E_initial, quantum, dt
                        )
                        
                        # Store results
                        result = {
                            'a_over_M': a_ratio,
                            'E_over_Ebrk': E_ratio,
                            'm': m,
                            'l': l,
                            'T_H': bh.T_H,
                            'Omega_H': bh.Omega_H,
                            'omega': omega,
                            'omega_eff': bh.omega_effective(omega, m),
                            'Delta_S_total': dS_tot,
                            'Delta_S_BH': dS_BH,
                            'Delta_S_rad': dS_rad,
                            'GSL_satisfied': dS_tot >= 0,
                            'GSL_marginal': (dS_tot >= 0) and (dS_tot < 1e-2),
                            'quantum': quantum
                        }
                        
                        self.results.append(result)
                        
                        if run_count % 50 == 0:
                            print(f"Progress: {run_count}/{total_runs} ({100*run_count/total_runs:.1f}%)")
        
        print(f"\nScan complete: {len(self.results)} valid configurations")
        
        # Convert to DataFrame for easy analysis
        self.df = pd.DataFrame(self.results)
        
        return self.df
    
    def analyze_results(self):
        """Analyze and summarize results"""
        if not hasattr(self, 'df'):
            print("No results to analyze. Run scan_parameter_space() first.")
            return
        
        print("\n" + "=" * 70)
        print("PARAMETER SPACE ANALYSIS SUMMARY")
        print("=" * 70)
        
        # Overall GSL satisfaction
        gsl_satisfied = self.df['GSL_satisfied'].sum()
        total = len(self.df)
        
        print(f"\nOverall GSL Satisfaction: {gsl_satisfied}/{total} ({100*gsl_satisfied/total:.1f}%)")
        
        # Marginal cases
        marginal = self.df['GSL_marginal'].sum()
        print(f"Marginal GSL (0 ≤ ΔS_total < 0.01): {marginal}/{total} ({100*marginal/total:.1f}%)")
        
        # By angular momentum
        print("\n" + "-" * 70)
        print("GSL Satisfaction by Angular Momentum (m):")
        print("-" * 70)
        for m in sorted(self.df['m'].unique()):
            df_m = self.df[self.df['m'] == m]
            satisfied = df_m['GSL_satisfied'].sum()
            marginal_m = df_m['GSL_marginal'].sum()
            total_m = len(df_m)
            min_dS = df_m['Delta_S_total'].min()
            
            print(f"m = {m:+2d}: {satisfied}/{total_m} satisfied, "
                  f"{marginal_m} marginal, min(ΔS_total) = {min_dS:.6e}")
        
        # By rotation
        print("\n" + "-" * 70)
        print("GSL Satisfaction by Rotation (a/M):")
        print("-" * 70)
        for a_ratio in sorted(self.df['a_over_M'].unique()):
            df_a = self.df[self.df['a_over_M'] == a_ratio]
            satisfied = df_a['GSL_satisfied'].sum()
            marginal_a = df_a['GSL_marginal'].sum()
            total_a = len(df_a)
            min_dS = df_a['Delta_S_total'].min()
            
            print(f"a/M = {a_ratio:.2f}: {satisfied}/{total_a} satisfied, "
                  f"{marginal_a} marginal, min(ΔS_total) = {min_dS:.6e}")
        
        # Critical regime identification
        print("\n" + "-" * 70)
        print("Critical Regime (most marginal cases):")
        print("-" * 70)
        
        # Find configurations with smallest ΔS_total
        critical = self.df.nsmallest(10, 'Delta_S_total')
        
        print(f"{'a/M':<8} {'E/Ebrk':<10} {'m':<5} {'ΔS_total':<15} {'GSL?':<8}")
        print("-" * 70)
        for _, row in critical.iterrows():
            print(f"{row['a_over_M']:<8.2f} {row['E_over_Ebrk']:<10.4f} "
                  f"{row['m']:<5} {row['Delta_S_total']:<15.6e} "
                  f"{'✓' if row['GSL_satisfied'] else '✗':<8}")
    
    def plot_results(self, save_dir='/home/claude/figures'):
        """Generate comprehensive plots"""
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        if not hasattr(self, 'df'):
            print("No results to plot. Run scan_parameter_space() first.")
            return
        
        # Plot 1: ΔS_total vs E/E_brk for different m values
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        a_values = sorted(self.df['a_over_M'].unique())
        
        for idx, a_ratio in enumerate(a_values[:4]):
            ax = axes[idx // 2, idx % 2]
            
            df_a = self.df[self.df['a_over_M'] == a_ratio]
            
            for m in sorted(df_a['m'].unique()):
                df_m = df_a[df_a['m'] == m]
                
                # Sort by E/E_brk for clean plotting
                df_m = df_m.sort_values('E_over_Ebrk')
                
                ax.plot(df_m['E_over_Ebrk'], df_m['Delta_S_total'], 
                       marker='o', label=f'm={m:+d}', linewidth=2, markersize=4)
            
            ax.axhline(y=0, color='k', linestyle='--', linewidth=1, alpha=0.5)
            ax.axhline(y=1e-2, color='r', linestyle=':', linewidth=1, alpha=0.5, 
                      label='Marginality threshold')
            
            ax.set_xscale('log')
            ax.set_yscale('log')
            ax.set_xlabel('$E_i / E_{brk}$', fontsize=12)
            ax.set_ylabel('$\\Delta S_{total}$', fontsize=12)
            ax.set_title(f'a/M = {a_ratio:.2f}', fontsize=13, fontweight='bold')
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/entropy_vs_energy.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {save_dir}/entropy_vs_energy.png")
        plt.close()
        
        # Plot 2: Heatmap of GSL marginality
        fig, ax = plt.subplots(figsize=(10, 8))
        
        for m in [0, 1, 2]:
            df_m = self.df[self.df['m'] == m]
            
            # Pivot table for heatmap
            pivot = df_m.pivot_table(
                values='Delta_S_total',
                index='a_over_M',
                columns='E_over_Ebrk',
                aggfunc='min'
            )
            
            if m == 1:  # Focus on co-rotating case
                im = ax.contourf(pivot.columns, pivot.index, 
                                np.log10(pivot.values + 1e-10),
                                levels=20, cmap='RdYlGn')
                
        ax.set_xlabel('$E_i / E_{brk}$', fontsize=14)
        ax.set_ylabel('$a / M$', fontsize=14)
        ax.set_title('GSL Marginality Map (m=+1, co-rotating)', 
                    fontsize=15, fontweight='bold')
        ax.set_xscale('log')
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('$\\log_{10}(\\Delta S_{total})$', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/gsl_heatmap.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {save_dir}/gsl_heatmap.png")
        plt.close()
        
        # Plot 3: Comparison of ΔS_BH vs ΔS_rad
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = {-2: 'blue', -1: 'cyan', 0: 'green', 1: 'orange', 2: 'red'}
        
        for m in sorted(self.df['m'].unique()):
            df_m = self.df[self.df['m'] == m]
            
            ax.scatter(np.abs(df_m['Delta_S_BH']), df_m['Delta_S_rad'],
                      alpha=0.5, s=30, c=colors.get(m, 'gray'), label=f'm={m:+d}')
        
        # Diagonal line (equal magnitudes)
        lim = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([0, lim], [0, lim], 'k--', alpha=0.5, label='|ΔS_BH| = ΔS_rad')
        
        ax.set_xlabel('$|\\Delta S_{BH}|$ (magnitude)', fontsize=14)
        ax.set_ylabel('$\\Delta S_{rad}$', fontsize=14)
        ax.set_title('Black Hole vs Radiation Entropy Changes', 
                    fontsize=15, fontweight='bold')
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{save_dir}/entropy_comparison.png', dpi=300, bbox_inches='tight')
        print(f"Saved: {save_dir}/entropy_comparison.png")
        plt.close()
        
        print(f"\nAll plots saved to {save_dir}/")


def run_full_analysis():
    """Run complete parameter space exploration and analysis"""
    print("=" * 70)
    print("FULL PARAMETER SPACE EXPLORATION")
    print("=" * 70)
    print()
    
    explorer = ParameterSpaceExplorer()
    
    # Run scan
    df = explorer.scan_parameter_space(
        a_over_M_values=[0.7, 0.9, 0.95, 0.99],
        E_over_Ebrk_values=np.logspace(-2, 1, 15),
        m_values=[-2, -1, 0, 1, 2],
        l_values=[0],
        quantum=True
    )
    
    # Analyze
    explorer.analyze_results()
    
    # Plot
    explorer.plot_results()
    
    # Save data
    output_file = '/home/claude/gsl_parameter_scan.csv'
    df.to_csv(output_file, index=False)
    print(f"\nData saved to: {output_file}")
    
    return explorer


if __name__ == "__main__":
    explorer = run_full_analysis()
