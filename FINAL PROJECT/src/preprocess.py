import os
import tarfile
import urllib.request
import numpy as np
import librosa
import scipy.fft as fft
from tqdm import tqdm
import glob

# Constants from guidelines
TARGET_SR = 17000
CHUNK_SIZE = 25000
RFFT_SIZE = CHUNK_SIZE // 2  # 12500 (after dropping the last bin)

def download_progress_hook(t):
    last_b = [0]
    def update_to(b=1, bsize=1, tsize=None):
        if tsize is not None:
            t.total = tsize
        t.update((b - last_b[0]) * bsize)
        last_b[0] = b
    return update_to

def download_librispeech(dest_dir="FINAL PROJECT/data"):
    """
    Downloads and extracts a clean subset of LibriSpeech (dev-clean, ~337MB)
    if it does not already exist.
    """
    os.makedirs(dest_dir, exist_ok=True)
    tar_path = os.path.join(dest_dir, "dev-clean.tar.gz")
    extract_path = os.path.join(dest_dir, "LibriSpeech")
    
    # Check if already extracted
    if os.path.exists(extract_path):
        print(f"Dataset already extracted at {extract_path}")
        return extract_path

    # Download if not present
    url = "http://www.openslr.org/resources/12/dev-clean.tar.gz"
    if not os.path.exists(tar_path):
        print(f"Downloading LibriSpeech dev-clean from {url}...")
        with tqdm(unit='B', unit_scale=True, unit_divisor=1024, miniters=1, desc="dev-clean.tar.gz") as t:
            urllib.request.urlretrieve(url, tar_path, reporthook=download_progress_hook(t))
        print("Download complete.")
    
    # Extract tar file
    print(f"Extracting {tar_path}...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=dest_dir)
    print("Extraction complete.")
    return extract_path

def get_audio_files(dataset_path):
    """
    Finds all FLAC/WAV audio files in the dataset path.
    """
    flac_files = glob.glob(os.path.join(dataset_path, "**/*.flac"), recursive=True)
    wav_files = glob.glob(os.path.join(dataset_path, "**/*.wav"), recursive=True)
    return sorted(flac_files + wav_files)

def process_audio_to_dataset(audio_paths, max_files=100):
    """
    Processes audio files into FFT magnitudes, base frequencies, and complex FFT coefficients.
    Saves phase information for reconstruction.
    """
    all_magnitudes = []
    all_frequencies = []
    all_complex_ffts = []
    
    base_frequencies = fft.rfftfreq(CHUNK_SIZE, 1/TARGET_SR)[:-1]
    
    # Limit number of files to process to control memory and speed
    selected_paths = audio_paths[:max_files]
    print(f"Processing {len(selected_paths)} audio files...")
    
    for path in tqdm(selected_paths, desc="Processing Audio Files"):
        try:
            # y is the audio time series, sr is the sampling rate
            y, sr = librosa.load(path, sr=TARGET_SR)
            N = len(y)
            
            # Chop into fixed chunks of size CHUNK_SIZE
            audio_parts = np.array([y[x:x+CHUNK_SIZE] for x in range(0, N, CHUNK_SIZE) if x+CHUNK_SIZE <= N])
            if len(audio_parts) == 0:
                continue
                
            # Perform Real FFT
            fourier_transforms = np.array([fft.rfft(part) for part in audio_parts])
            
            # Extract magnitude and drop the last bin to match base_frequencies (12500)
            fourier_mag = np.abs(fourier_transforms)[:, :-1].astype(np.float32)
            
            all_magnitudes.append(fourier_mag)
            # Repeat base frequencies for each chunk
            all_frequencies.append(np.tile(base_frequencies, (len(audio_parts), 1)).astype(np.float32))
            # Store the original complex FFT (size 12501) for reconstruction
            all_complex_ffts.append(fourier_transforms)
            
        except Exception as e:
            print(f"Error processing {path}: {e}")
            continue
            
    if len(all_magnitudes) == 0:
        raise ValueError("No audio chunks could be processed. Please check the dataset path.")
        
    total_magnitudes = np.concatenate(all_magnitudes, axis=0)
    total_frequencies = np.concatenate(all_frequencies, axis=0)
    total_complex_ffts = np.concatenate(all_complex_ffts, axis=0)
    
    print(f"Dataset generated: {total_magnitudes.shape[0]} chunks of size {RFFT_SIZE}")
    return total_magnitudes, total_frequencies, total_complex_ffts
