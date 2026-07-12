import numpy as np
import scipy.fft as fft
import soundfile as sf

def reconstruct_with_phase(mags, original_complex_fft):
    """
    Reconstructs the time-domain waveform from the decrypted magnitudes
    and the phase from the original complex FFT.
    
    mags: shape (N, 12500) - decrypted magnitudes
    original_complex_fft: shape (N, 12501) - complex FFT coefficients from preprocessing
    """
    # Extract the true phase
    true_phase = np.angle(original_complex_fft)
    
    # Pad magnitudes from size 12500 back to 12501 by adding a zero at the end
    # mode='constant' defaults to padding with zeros
    padded_mags = np.pad(mags, ((0, 0), (0, 1)), mode='constant')
    
    # Rebuild complex FFT coefficients using Euler's formula: R = |R| * e^(i * theta)
    rebuilt_complex = padded_mags * np.exp(1j * true_phase)
    
    # Perform Inverse Real Fast Fourier Transform (irFFT)
    # axis=1 ensures we perform irfft along the frequency bin axis for each chunk
    waves = fft.irfft(rebuilt_complex, axis=1)
    
    # Flatten/concatenate all chunks back into a continuous time-domain waveform
    return waves.flatten()

def save_reconstructed_audio(waveform, output_path, target_sr=17000):
    """
    Saves the reconstructed waveform as a WAV file.
    """
    sf.write(output_path, waveform, target_sr)
    print(f"Reconstructed audio successfully saved to {output_path}")
