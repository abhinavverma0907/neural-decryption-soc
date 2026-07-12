import numpy as np

def generate_permutation_key(size=12500, seed=42):
    """
    Generates a permutation key and its inverse key using a seed.
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(size)
    inv_perm = np.zeros_like(perm)
    inv_perm[perm] = np.arange(size)
    return perm, inv_perm

def encrypt_permutation(magnitudes, perm):
    """
    Encrypts magnitudes by permuting the frequency bins.
    magnitudes: shape (N, size)
    perm: shape (size,)
    """
    return magnitudes[:, perm]

def decrypt_permutation(magnitudes, inv_perm):
    """
    Decrypts magnitudes by applying the inverse permutation.
    """
    return magnitudes[:, inv_perm]

def encrypt_caesar(magnitudes, shift):
    """
    Encrypts magnitudes by a cyclic shift (roll) along the frequency axis.
    magnitudes: shape (N, size)
    shift: integer shift value
    """
    return np.roll(magnitudes, shift, axis=1)

def decrypt_caesar(magnitudes, shift):
    """
    Decrypts magnitudes by reversing the cyclic shift.
    """
    return np.roll(magnitudes, -shift, axis=1)
