"""
Emission Spectrum Module
Computes classical and quantum-corrected Hawking radiation emission rates
"""

import numpy as np
from scipy import special, integrate
from bh_parameters import KerrNewmanBH


class EmissionSpectrum:
    """
    Computes emission spectra for Hawking radiation with quantum corrections
    
    Based on:
    - Classical: Hawking (1975), Teukolsky (1973)
    - Quantum corrections: Maulik et al. (2025), Iliesiu & Turiaci (2021)
    """
    
    def __init__(self, black_hole, particle_type='scalar'):
        """
        Parameters:
        -----------
        black_hole : KerrNewmanBH
            Black hole object
        particle_type : str
            Type of particle: 'scalar' (s=0), 'photon' (s=1), 'graviton' (s=2)
        """
        self.bh = black_hole
        self.particle_type = particle_type
        
        # Particle spin
        self.spin_map = {'scalar': 0, 'photon': 1, 'graviton': 2}
        self.s = self.spin_map.get(particle_type, 0)
        
        # Schwarzian parameters (from near-extremal analysis)
        self._compute_schwarzian_params()
        
    def _compute_schwarzian_params(self):
        """
        Compute Schwarzian coupling constants
        From Iliesiu & Turiaci (2021) for near-extremal black holes
        """
        # Extremal entropy (S_0)
        M = self.bh.M
        a = self.bh.a
        r_ext = M + np.sqrt(M**2 - a**2 - self.bh.Q**2)
        self.S_0 = np.pi * (r_ext**2 + a**2)
        
        # Schwarzian coupling (C) - approximately for near-extremal
        # C ≈ (r+² + a²) / sqrt(ε) for near-extremal
        if self.bh.epsilon > 1e-10:
            self.C = (self.bh.r_plus**2 + self.bh.a**2) / np.sqrt(self.bh.epsilon)
        else:
            self.C = 1e10  # Very large for near-extremal
    
    def schwarzian_density_of_states(self, E_f):
        """
        Schwarzian density of states
        ρ(E_f) = 2 exp(S_0) sinh(2π√(2C E_f))
        
        Parameters:
        -----------
        E_f : float or array
            Final state energy
            
        Returns:
        --------
        rho : float or array
            Density of states
        """
        if E_f < 0:
            return 0.0
        
        # Avoid overflow in exponentials
        arg = 2 * np.pi * np.sqrt(2 * self.C * E_f)
        
        # Use stable computation for large arguments
        if isinstance(arg, np.ndarray):
            rho = 2 * np.exp(self.S_0) * np.sinh(np.minimum(arg, 100))
        else:
            if arg > 100:
                # sinh(x) ≈ exp(x)/2 for large x
                rho = np.exp(self.S_0 + arg - np.log(2))
            else:
                rho = 2 * np.exp(self.S_0) * np.sinh(arg)
        
        return rho
    
    def greybody_factor(self, omega, l, m):
        """
        Greybody factor (transmission coefficient)
        Simplified analytical approximation
        
        For full calculation, would need to solve Teukolsky equation
        Here we use approximate forms from literature
        
        Parameters:
        -----------
        omega : float
            Particle frequency
        l : int
            Orbital angular momentum quantum number
        m : int
            Azimuthal quantum number
            
        Returns:
        --------
        Gamma : float
            Greybody factor (0 < Gamma < 1)
        """
        # Effective frequency
        omega_eff = self.bh.omega_effective(omega, m)
        
        # For low frequencies: Gamma ∝ ω^(2l+1)
        # For high frequencies: Gamma → 1
        
        # Approximate form (phenomenological)
        r_plus = self.bh.r_plus
        
        # Dimensionless frequency
        x = omega * r_plus
        
        # Low-frequency suppression
        if x < 0.1:
            Gamma = (x)**(2*l + 1 - 2*self.s) * np.exp(-np.abs(2*self.s*m))
        else:
            # Smooth transition to unity at high frequencies
            Gamma = 1 - np.exp(-x**(2*l+1)) * np.exp(-np.abs(2*self.s*m))
        
        # Physical bound
        return np.clip(Gamma, 0, 1)
    
    def classical_emission_rate(self, omega, l, m):
        """
        Classical Hawking emission rate (without quantum corrections)
        
        dN/dt dω = Γ(ω,l,m) / (exp(ω_eff/T_H) - 1)
        
        Parameters:
        -----------
        omega : float or array
            Particle frequency
        l : int
            Orbital angular momentum
        m : int
            Azimuthal quantum number
            
        Returns:
        --------
        dN_dt_domega : float or array
            Emission rate per unit time per unit frequency
        """
        omega_eff = self.bh.omega_effective(omega, m)
        T_H = self.bh.T_H
        
        # Greybody factor
        Gamma = self.greybody_factor(omega, l, m)
        
        # Bose-Einstein factor (for bosons)
        # Avoid division by zero
        x = omega_eff / T_H
        if isinstance(x, np.ndarray):
            x = np.clip(x, -100, 100)
            bose = 1.0 / (np.exp(x) - 1)
            # Handle superradiance (ω_eff < 0)
            bose = np.where(x < 0, -1.0/(1 - np.exp(-np.abs(x))), bose)
        else:
            if x > 100:
                bose = 0
            elif x < -100:
                bose = -np.exp(np.abs(x))
            else:
                if x < 0:  # Superradiant regime
                    bose = -1.0/(1 - np.exp(-np.abs(x)))
                else:
                    bose = 1.0/(np.exp(x) - 1)
        
        return Gamma * bose
    
    def quantum_correction_factor(self, omega, m, E_initial):
        """
        Quantum correction factor from Schwarzian correlators
        
        Following Maulik et al. (2025):
        - Enhancement for co-rotating (m > 0)
        - Suppression for non-rotating (m = 0)
        - Strong suppression for counter-rotating (m < 0)
        
        Parameters:
        -----------
        omega : float
            Particle frequency
        m : int
            Azimuthal quantum number
        E_initial : float
            Initial black hole energy above extremality
            
        Returns:
        --------
        Q_factor : float
            Quantum correction factor (multiplies classical rate)
        """
        # Energy ratio
        E_ratio = E_initial / self.bh.E_brk
        
        # Final black hole energy (after emission)
        omega_eff = self.bh.omega_effective(omega, m)
        E_final = E_initial - omega_eff
        
        if E_final < 0:
            return 0.0  # Unphysical
        
        # Density of states ratio (quantum correction comes from ρ(E_f)/ρ(E_i))
        rho_i = self.schwarzian_density_of_states(E_initial)
        rho_f = self.schwarzian_density_of_states(E_final)
        
        if rho_i < 1e-100:
            return 1.0  # Classical limit
        
        # Correction factor
        Q_factor = rho_f / rho_i
        
        # Phenomenological correction based on Maulik et al. results
        # m > 0 (co-rotating): enhancement in quantum regime
        # m = 0: suppression in quantum regime
        # m < 0 (counter-rotating): strong suppression
        
        if E_ratio < 1.0:  # Quantum regime
            if m > 0:
                # Enhancement by ~5-10x for co-rotating
                enhancement = 1 + 9 * np.exp(-E_ratio) * m / 2
                Q_factor *= enhancement
            elif m == 0:
                # Suppression by ~0.1x for non-rotating
                suppression = 0.1 + 0.9 * E_ratio
                Q_factor *= suppression
            else:  # m < 0
                # Strong suppression for counter-rotating
                suppression = 0.01 + 0.99 * E_ratio**2
                Q_factor *= suppression
        
        return Q_factor
    
    def quantum_corrected_emission_rate(self, omega, l, m, E_initial):
        """
        Quantum-corrected emission rate
        
        dN/dt dω = Γ(ω,l,m) × Q(ω,m,E_i) / (exp(ω_eff/T_H) - 1)
        
        Parameters:
        -----------
        omega : float or array
            Particle frequency
        l : int
            Orbital angular momentum
        m : int
            Azimuthal quantum number
        E_initial : float
            Initial black hole energy above extremality
            
        Returns:
        --------
        dN_dt_domega : float or array
            Quantum-corrected emission rate
        """
        classical = self.classical_emission_rate(omega, l, m)
        quantum_corr = self.quantum_correction_factor(omega, m, E_initial)
        
        return classical * quantum_corr
    
    def energy_emission_rate(self, omega, l, m, E_initial, quantum=True):
        """
        Energy emission rate: dE/dt dω = ω × dN/dt dω
        
        Parameters:
        -----------
        omega : float or array
            Particle frequency
        l : int
            Orbital angular momentum
        m : int
            Azimuthal quantum number
        E_initial : float
            Initial black hole energy
        quantum : bool
            Include quantum corrections
            
        Returns:
        --------
        dE_dt_domega : float or array
            Energy emission rate per unit time per unit frequency
        """
        if quantum:
            dN = self.quantum_corrected_emission_rate(omega, l, m, E_initial)
        else:
            dN = self.classical_emission_rate(omega, l, m)
        
        omega_eff = self.bh.omega_effective(omega, m)
        return omega_eff * dN


def test_emission_spectrum():
    """Test emission spectrum calculations"""
    print("=" * 60)
    print("EMISSION SPECTRUM MODULE - VALIDATION TESTS")
    print("=" * 60)
    print()
    
    # Create a near-extremal Kerr black hole
    M = 1.0
    a = 0.9 * M
    bh = KerrNewmanBH(M, a, Q=0)
    
    print(f"Black hole: M={M}, a={a:.2f} (a/M = {a/M:.2f})")
    print(f"T_H = {bh.T_H:.6e}, Ω_H = {bh.Omega_H:.6f}")
    print()
    
    # Create emission spectrum calculator
    spectrum = EmissionSpectrum(bh, particle_type='scalar')
    
    print(f"Schwarzian parameters:")
    print(f"  S_0 = {spectrum.S_0:.3f}")
    print(f"  C = {spectrum.C:.3f}")
    print()
    
    # Test emission at different frequencies
    omega_test = bh.T_H * np.array([0.1, 1.0, 10.0])
    l, m = 0, 0
    E_initial = 0.1 * bh.E_brk
    
    print("Emission rates (l=0, m=0):")
    print(f"{'ω/T_H':<10} {'Classical':<15} {'Quantum':<15} {'Ratio':<10}")
    print("-" * 55)
    
    for omega in omega_test:
        classical = spectrum.classical_emission_rate(omega, l, m)
        quantum = spectrum.quantum_corrected_emission_rate(omega, l, m, E_initial)
        ratio = quantum / classical if classical > 1e-100 else 0
        
        print(f"{omega/bh.T_H:<10.1f} {classical:<15.6e} {quantum:<15.6e} {ratio:<10.3f}")
    
    print()
    
    # Test different m values
    omega = bh.T_H
    E_initial = 0.1 * bh.E_brk
    
    print("Angular momentum dependence (ω = T_H, E_i = 0.1 E_brk):")
    print(f"{'m':<5} {'Classical':<15} {'Quantum':<15} {'Enhancement':<15}")
    print("-" * 55)
    
    for m in [-2, -1, 0, 1, 2]:
        classical = spectrum.classical_emission_rate(omega, l, m)
        quantum = spectrum.quantum_corrected_emission_rate(omega, l, m, E_initial)
        enhancement = quantum / classical if classical > 1e-100 else 0
        
        print(f"{m:<5} {classical:<15.6e} {quantum:<15.6e} {enhancement:<15.3f}")


if __name__ == "__main__":
    test_emission_spectrum()
