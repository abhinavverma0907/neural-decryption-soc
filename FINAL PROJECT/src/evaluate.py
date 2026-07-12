import numpy as np

def calculate_mse(original, reconstructed):
    """
    Calculates the Mean Squared Error between two arrays.
    """
    return np.mean((original - reconstructed) ** 2)

def calculate_snr(original_signal, reconstructed_signal):
    """
    Calculates the Signal-to-Noise Ratio (SNR) in dB between
    the original signal and the reconstructed signal.
    """
    signal_power = np.sum(original_signal ** 2)
    noise_power = np.sum((original_signal - reconstructed_signal) ** 2)
    
    if noise_power == 0:
        return float('inf')
        
    snr = 10 * np.log10(signal_power / noise_power)
    return snr

def calculate_spectral_convergence(original_mags, reconstructed_mags):
    """
    Calculates the Spectral Convergence between two magnitude spectrograms.
    Spectral Convergence is a standard measure of spectrogram similarity.
    """
    numerator = np.linalg.norm(original_mags - reconstructed_mags, 'fro')
    denominator = np.linalg.norm(original_mags, 'fro')
    
    if denominator == 0:
        return 0.0
        
    return numerator / denominator
