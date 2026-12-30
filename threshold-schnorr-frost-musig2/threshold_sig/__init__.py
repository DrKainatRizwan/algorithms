"""Threshold and multi-party Schnorr signatures over secp256k1.

Every protocol in this package (single signer, FROST, ROAST and MuSig2)
produces an ordinary 64-byte BIP-340 signature, so one verifier serves all.
The arithmetic is not constant-time: study and experiment, do not deploy.
"""

from .curve import G, INFINITY, N, P, Point, batch_verify, public_key, sign, verify
from .frost import FrostSigner, aggregate, sign_with_quorum
from .musig2 import KeyAggContext, MuSigSigner
from .roast import Behaviour, run_roast
from .sharing import KeyPackage, run_dkg, trusted_dealer

__all__ = [
    "G", "INFINITY", "N", "P", "Point", "public_key", "sign", "verify", "batch_verify",
    "KeyPackage", "trusted_dealer", "run_dkg", "FrostSigner", "aggregate",
    "sign_with_quorum", "KeyAggContext", "MuSigSigner", "Behaviour", "run_roast",
]
