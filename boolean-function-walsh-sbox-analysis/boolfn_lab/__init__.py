"""boolfn_lab: Walsh spectra, algebraic immunity and S-box analysis from scratch."""
from .algebraic import algebraic_immunity, find_annihilator, has_annihilator
from .construct import (hill_climb_balanced, inner_product_bent, majority,
                        maiorana_mcfarland_bent, maiorana_mcfarland_resilient)
from .gf import GF2n
from .properties import (absolute_indicator, algebraic_degree, correlation_immunity,
                         dual_bent, is_balanced, is_bent, nonlinearity, profile,
                         resiliency, satisfies_pc)
from .sbox import (aes_sbox, ddt, differential_uniformity, gold_sbox, inverse_sbox,
                   lat, sbox_nonlinearity)
from .transforms import anf, autocorrelation, walsh_spectrum, wht

__all__ = [n for n in dir() if not n.startswith("_")]
