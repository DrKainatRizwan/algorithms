"""Approximate-membership filters implemented from scratch: Bloom, cuckoo, quotient and xor."""
from .analysis import (FilterReport, bits_per_key, bloom_bits_per_key, compare, false_negatives,
                       information_lower_bound, measure_fpr, wilson_interval)
from .bloom import BloomFilter
from .cuckoo import CuckooFilter
from .hashing import hash64, mix64
from .quotient import QuotientFilter
from .xor_filter import ConstructionError, XorFilter

__all__ = [
    "BloomFilter", "CuckooFilter", "QuotientFilter", "XorFilter", "ConstructionError",
    "FilterReport", "bits_per_key", "bloom_bits_per_key", "compare", "false_negatives",
    "information_lower_bound", "measure_fpr", "wilson_interval", "hash64", "mix64",
]
