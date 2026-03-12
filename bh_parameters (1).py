"""
Black Hole Parameters Module
Computes thermodynamic quantities for Kerr-Newman black holes
"""

import numpy as np
from scipy import special

class KerrNewmanBH:
    """
    Kerr-Newman black hole thermodynamic properties
    
    Parameters:
    -----------
    M : float
        Black hole mass (in Planck units or geometric units where G=c=ℏ=1)
    a : float
        Rotation parameter (J = Ma, where J is angular momentum)
    Q : float
        Electric charge (default 0 for Kerr black hole)
    """
    
    def __init__(self, M, a, Q=0):
        self.M = M
        self.a = a
        self.Q = Q
        
        # Compute extremality parameter
        self.epsilon = M**2 - (a**2 + Q**2)
        
        if self.epsilon < 0:
            raise ValueError("Parameters describe a naked singularity (ε < 0)")
        
        # Compute horizon radii
        self.r_plus = M + np.sqrt(self.epsilon)
        self.r_minus = M - np.sqrt(self.epsilon)
        
        # Compute thermodynamic quantities
        self._compute_thermodynamics()
        
    def _compute_thermodynamics(self):
        """Compute temperature, entropy, angular velocity, potential"""
        
        # Hawking temperature
        self.T_H = (self.r_plus - self.r_minus) / (4 * np.pi * (self.r_plus**2 + self.a**2))
        
        # Bekenstein-Hawking entropy
        self.S_BH = np.pi * (self.r_plus**2 + self.a**2)
        
        # Angular velocity of horizon
        self.Omega_H = self.a / (self.r_plus**2 + self.a**2)
        
        # Electric potential (for Kerr-Newman)
        if self.Q != 0:
            self.Phi_H = self.Q * self.r_plus / (self.r_plus**2 + self.a**2)
        else:
            self.Phi_H = 0
            
        # Breakdown energy scale (where quantum corrections become important)
        # Using extremal values for r_0 and a_0
        r_0 = self.M  # Approximate for near-extremal
        a_0 = self.a
        self.E_brk = r_0 * np.sqrt(r_0**2 + a_0**2)
        
    def omega_effective(self, omega, m, e=0):
        """
        Compute effective frequency seen by the black hole
        
        Parameters:
        -----------
        omega : float or array
            Particle frequency
        m : int
            Azimuthal quantum number (angular momentum projection)
        e : float
            Particle charge (default 0)
            
        Returns:
        --------
        omega_eff : float or array
            Effective frequency
        """
        return omega - m * self.Omega_H - e * self.Phi_H
    
    def extremality_ratio(self):
        """Return a/M ratio"""
        return self.a / self.M
    
    def is_near_extremal(self, threshold=0.1):
        """Check if black hole is near-extremal"""
        return self.epsilon < threshold * self.M**2
    
    def __repr__(self):
        return (f"KerrNewmanBH(M={self.M:.3f}, a={self.a:.3f}, Q={self.Q:.3f})\n"
                f"  r+ = {self.r_plus:.3f}\n"
                f"  T_H = {self.T_H:.6e}\n"
                f"  S_BH = {self.S_BH:.3f}\n"
                f"  Ω_H = {self.Omega_H:.6f}\n"
                f"  E_brk = {self.E_brk:.3f}\n"
                f"  ε = {self.epsilon:.6e}")


def validate_schwarzschild():
    """Validation test: Schwarzschild limit (a=0, Q=0)"""
    M = 1.0
    bh = KerrNewmanBH(M, a=0, Q=0)
    
    # Expected values for Schwarzschild
    T_expected = 1 / (8 * np.pi * M)
    S_expected = 4 * np.pi * M**2
    
    print("Schwarzschild Validation:")
    print(f"  Temperature: {bh.T_H:.6e} (expected: {T_expected:.6e})")
    print(f"  Entropy: {bh.S_BH:.6f} (expected: {S_expected:.6f})")
    print(f"  Match: {np.isclose(bh.T_H, T_expected) and np.isclose(bh.S_BH, S_expected)}")
    print()
    
    return bh


def validate_extremal_limit():
    """Validation test: Extremal limit (a → M)"""
    M = 1.0
    
    print("Extremal Limit Validation:")
    for a_ratio in [0.9, 0.99, 0.999, 0.9999]:
        a = a_ratio * M
        bh = KerrNewmanBH(M, a, Q=0)
        print(f"  a/M = {a_ratio}: T_H = {bh.T_H:.6e}, ε = {bh.epsilon:.6e}")
    print()


if __name__ == "__main__":
    print("=" * 60)
    print("BLACK HOLE PARAMETERS MODULE - VALIDATION TESTS")
    print("=" * 60)
    print()
    
    # Test 1: Schwarzschild
    validate_schwarzschild()
    
    # Test 2: Extremal limit
    validate_extremal_limit()
    
    # Test 3: Near-extremal Kerr
    print("Near-Extremal Kerr Example:")
    bh = KerrNewmanBH(M=1.0, a=0.95, Q=0)
    print(bh)
