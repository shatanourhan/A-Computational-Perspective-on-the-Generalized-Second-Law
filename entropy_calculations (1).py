"""
Entropy Calculations Module
Computes black hole and radiation entropy changes during Hawking evaporation
"""

import numpy as np
from scipy import integrate, special
from bh_parameters import KerrNewmanBH
from emission_spectrum import EmissionSpectrum


class EntropyCalculator:
    """
    Calculates entropy changes during Hawking radiation
    Tests the Generalized Second Law: ΔS_total = ΔS_BH + ΔS_rad ≥ 0
    """
    
    def __init__(self, black_hole, particle_type='scalar'):
        """
        Parameters:
        -----------
        black_hole : KerrNewmanBH
            Black hole object
        particle_type : str
            Type of emitted particle
        """
        self.bh = black_hole
        self.spectrum = EmissionSpectrum(black_hole, particle_type)
        
    def delta_S_BH(self, omega, m, e=0):
        """
        Black hole entropy change from first law
        
        dM = T_H dS_BH + Ω_H dJ + Φ_H dQ
        
        For particle emission:
        dM = -ω_eff
        dJ ≈ -m ω_eff / Ω_H
        
        Therefore:
        ΔS_BH = (dM - Ω_H dJ - Φ_H dQ) / T_H
              = -(1 - m) ω_eff / T_H
        
        Parameters:
        -----------
        omega : float or array
            Particle frequency
        m : int
            Azimuthal quantum number
        e : float
            Particle charge
            
        Returns:
        --------
        Delta_S_BH : float or array
            Black hole entropy change (negative for emission)
        """
        omega_eff = self.bh.omega_effective(omega, m, e)
        T_H = self.bh.T_H
        
        # The (1-m) factor is crucial for rotating particles
        Delta_S_BH = -(1 - m) * omega_eff / T_H
        
        return Delta_S_BH
    
    def radiation_entropy_per_mode(self, omega, m):
        """
        Statistical entropy per radiation mode
        
        For bosons: s(n) = (1+n)ln(1+n) - n ln(n)
        where n = 1/(exp(ω_eff/T_H) - 1) is Bose-Einstein occupation
        
        Parameters:
        -----------
        omega : float or array
            Particle frequency
        m : int
            Azimuthal quantum number
            
        Returns:
        --------
        s : float or array
            Entropy per mode
        """
        omega_eff = self.bh.omega_effective(omega, m)
        T_H = self.bh.T_H
        
        # Bose-Einstein occupation number
        x = omega_eff / T_H
        
        # Handle numerical issues
        if isinstance(x, np.ndarray):
            x = np.clip(x, -100, 100)
            n = np.where(x > 0, 1.0/(np.exp(x) - 1), 0)
        else:
            if x > 100:
                n = 0
            elif x < 0:
                # Superradiant regime: negative occupation
                n = -1.0/(1 - np.exp(-np.abs(x)))
            else:
                n = 1.0/(np.exp(x) - 1)
        
        # Entropy formula
        # Handle n=0 and n<0 cases
        # NOTE: For superradiant modes (ω_eff < 0), the physics is subtle
        # We return 0 entropy for now (can be refined based on literature)
        
        if isinstance(n, np.ndarray):
            s = np.zeros_like(n)
            
            # n > 0: standard formula
            mask_pos = n > 1e-10
            s[mask_pos] = ((1 + n[mask_pos]) * np.log(1 + n[mask_pos]) - 
                          n[mask_pos] * np.log(n[mask_pos]))
            
            # n ≈ 0: s ≈ 0
            # n < 0 (superradiant): set to 0 for now (requires careful treatment)
        else:
            if n > 1e-10:
                s = (1 + n) * np.log(1 + n) - n * np.log(n)
            else:
                # For n ≤ 0 (including superradiant), set s = 0
                # This is conservative; superradiance requires separate analysis
                s = 0
        
        return s
    
    def delta_S_rad(self, omega, l, m, E_initial, quantum=True, dt=1.0):
        """
        Radiation entropy change
        
        ΔS_rad = s(n) × dN/dt dω × dt
        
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
        dt : float
            Time interval
            
        Returns:
        --------
        Delta_S_rad : float or array
            Radiation entropy change (positive for emission)
        """
        # Entropy per mode
        s = self.radiation_entropy_per_mode(omega, m)
        
        # Emission rate
        if quantum:
            dN_dt = self.spectrum.quantum_corrected_emission_rate(omega, l, m, E_initial)
        else:
            dN_dt = self.spectrum.classical_emission_rate(omega, l, m)
        
        return s * dN_dt * dt
    
    def delta_S_total(self, omega, l, m, E_initial, quantum=True, dt=1.0):
        """
        Total entropy change: ΔS_total = ΔS_BH + ΔS_rad
        
        GSL requires: ΔS_total ≥ 0
        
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
        dt : float
            Time interval
            
        Returns:
        --------
        Delta_S_total : float or array
            Total entropy change
        Delta_S_BH : float or array
            Black hole entropy change
        Delta_S_rad : float or array
            Radiation entropy change
        """
        # Check for superradiant regime
        omega_eff = self.bh.omega_effective(omega, m)
        
        # For superradiant modes (ω_eff < 0), analysis is more complex
        # Skip these for now and return zeros
        if omega_eff < 0:
            return 0.0, 0.0, 0.0
        
        # Get emission rate to scale ΔS_BH properly
        if quantum:
            dN_dt = self.spectrum.quantum_corrected_emission_rate(omega, l, m, E_initial)
        else:
            dN_dt = self.spectrum.classical_emission_rate(omega, l, m)
        
        # Black hole entropy change per emission
        dS_BH_per_particle = self.delta_S_BH(omega, m)
        Delta_S_BH = dS_BH_per_particle * dN_dt * dt
        
        # Radiation entropy change
        Delta_S_rad = self.delta_S_rad(omega, l, m, E_initial, quantum, dt)
        
        # Total
        Delta_S_total = Delta_S_BH + Delta_S_rad
        
        return Delta_S_total, Delta_S_BH, Delta_S_rad
    
    def integrated_entropy_change(self, omega_range, l, m, E_initial, 
                                  quantum=True, dt=1.0):
        """
        Integrate entropy changes over frequency range
        
        Parameters:
        -----------
        omega_range : tuple
            (omega_min, omega_max)
        l, m : int
            Quantum numbers
        E_initial : float
            Initial black hole energy
        quantum : bool
            Include quantum corrections
        dt : float
            Time interval
            
        Returns:
        --------
        S_total_integrated : float
            Integrated total entropy change
        """
        omega_min, omega_max = omega_range
        
        def integrand(omega):
            dS_tot, _, _ = self.delta_S_total(omega, l, m, E_initial, quantum, dt)
            return dS_tot
        
        result, error = integrate.quad(integrand, omega_min, omega_max, 
                                       epsabs=1e-8, epsrel=1e-8)
        
        return result


def test_entropy_calculations():
    """Test entropy calculation module"""
    print("=" * 70)
    print("ENTROPY CALCULATIONS MODULE - VALIDATION & GSL TESTS")
    print("=" * 70)
    print()
    
    # Test 1: Schwarzschild (should match literature)
    print("Test 1: Schwarzschild Black Hole")
    print("-" * 70)
    M = 1.0
    bh_schw = KerrNewmanBH(M, a=0, Q=0)
    entropy_calc = EntropyCalculator(bh_schw, 'scalar')
    
    omega = bh_schw.T_H  # ω ~ T_H
    l, m = 0, 0
    E_initial = 0.5 * bh_schw.E_brk
    
    dS_tot, dS_BH, dS_rad = entropy_calc.delta_S_total(omega, l, m, E_initial, 
                                                        quantum=False, dt=1.0)
    
    print(f"  ω = {omega:.6e}")
    print(f"  ΔS_BH = {dS_BH:.6e}")
    print(f"  ΔS_rad = {dS_rad:.6e}")
    print(f"  ΔS_total = {dS_tot:.6e}")
    print(f"  GSL satisfied: {dS_tot >= 0}")
    print()
    
    # Test 2: Kerr with m=0 (non-rotating particles)
    print("Test 2: Kerr Black Hole (m=0, non-rotating particles)")
    print("-" * 70)
    bh_kerr = KerrNewmanBH(M=1.0, a=0.9, Q=0)
    entropy_calc = EntropyCalculator(bh_kerr, 'scalar')
    
    E_initial = 0.1 * bh_kerr.E_brk
    omega = bh_kerr.T_H
    
    for quantum in [False, True]:
        dS_tot, dS_BH, dS_rad = entropy_calc.delta_S_total(omega, l, m, E_initial,
                                                            quantum=quantum, dt=1.0)
        corr_type = "Quantum" if quantum else "Classical"
        print(f"  {corr_type}:")
        print(f"    ΔS_BH = {dS_BH:.6e}")
        print(f"    ΔS_rad = {dS_rad:.6e}")
        print(f"    ΔS_total = {dS_tot:.6e}")
        print(f"    GSL satisfied: {dS_tot >= 0}")
    print()
    
    # Test 3: Kerr with m=+1 (co-rotating particles) - THE INTERESTING CASE
    print("Test 3: Kerr Black Hole (m=+1, co-rotating particles)")
    print("-" * 70)
    
    m = 1
    
    print(f"  a/M = 0.9, E_i/E_brk = 0.1:")
    for quantum in [False, True]:
        dS_tot, dS_BH, dS_rad = entropy_calc.delta_S_total(omega, l, m, E_initial,
                                                            quantum=quantum, dt=1.0)
        corr_type = "Quantum" if quantum else "Classical"
        print(f"    {corr_type}:")
        print(f"      ΔS_BH = {dS_BH:.6e} (note the (1-m) factor reduces this!)")
        print(f"      ΔS_rad = {dS_rad:.6e}")
        print(f"      ΔS_total = {dS_tot:.6e}")
        print(f"      GSL satisfied: {dS_tot >= 0}")
    print()
    
    # Test 4: Near-extremal with m=+1 (critical case)
    print("Test 4: Near-Extremal Kerr (a/M=0.99, m=+1) - Critical Case")
    print("-" * 70)
    
    bh_extreme = KerrNewmanBH(M=1.0, a=0.99, Q=0)
    entropy_calc = EntropyCalculator(bh_extreme, 'scalar')
    
    E_initial = 0.1 * bh_extreme.E_brk
    omega = bh_extreme.T_H
    
    dS_tot, dS_BH, dS_rad = entropy_calc.delta_S_total(omega, l, m, E_initial,
                                                        quantum=True, dt=1.0)
    
    print(f"  T_H = {bh_extreme.T_H:.6e}")
    print(f"  Ω_H = {bh_extreme.Omega_H:.6f}")
    print(f"  ω_eff = {bh_extreme.omega_effective(omega, m):.6e}")
    print(f"  ΔS_BH = {dS_BH:.6e}")
    print(f"  ΔS_rad = {dS_rad:.6e}")
    print(f"  ΔS_total = {dS_tot:.6e}")
    print(f"  GSL satisfied: {dS_tot >= 0}")
    print(f"  GSL marginality: {dS_tot < 1e-2}")
    print()


if __name__ == "__main__":
    test_entropy_calculations()
