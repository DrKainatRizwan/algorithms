"""Leveled homomorphic encryption (BFV and CKKS) built from scratch on NumPy.

The parameters used here favour readability and speed over security.  Do not
use this package to protect real data.
"""

from .attacks import FloodedDecryptor, recover_secret_from_decryption
from .bfv import BFV, BFVCiphertext
from .ckks import CKKS, CKKSCiphertext
from .circuits import (encrypted_matvec, encrypted_polyval, encrypted_slot_sum,
                       matvec_steps, power_of_two_steps)
from .keys import KeySwitchKey, PublicKey, SecretKey
from .ring import RingContext, find_ntt_primes, find_primes_near

__all__ = [
    "BFV", "BFVCiphertext", "CKKS", "CKKSCiphertext", "FloodedDecryptor",
    "KeySwitchKey", "PublicKey", "RingContext", "SecretKey",
    "encrypted_matvec", "encrypted_polyval", "encrypted_slot_sum",
    "find_ntt_primes", "find_primes_near",
    "matvec_steps", "power_of_two_steps",
    "recover_secret_from_decryption",
]
