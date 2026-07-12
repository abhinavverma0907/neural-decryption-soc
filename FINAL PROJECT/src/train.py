import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
import os

class SpeechFFTDataset(Dataset):
    def __init__(self, clean_mags, cipher_mags):
        self.clean_mags = torch.tensor(clean_mags, dtype=torch.float32)
        self.cipher_mags = torch.tensor(cipher_mags, dtype=torch.float32)
        
    def __len__(self):
        return len(self.clean_mags)
        
    def __getitem__(self, idx):
        return self.cipher_mags[idx], self.clean_mags[idx]

def train_gan(generator, discriminator, dataset, epochs=50, batch_size=128, lr_g=1e-4, lr_d=5e-5, lambda_l1=100.0, device="cuda", checkpoint_dir="checkpoints"):
    """
    Trains the Speech Decryption GAN model with optimizations for RTX 5060:
    - FP16 Mixed Precision Training (AMP) to maximize GPU core utilization.
    - Dataset splitting into Train and Validation sets.
    - Saves the best generator checkpoint based on validation MSE.
    """
    generator.to(device)
    discriminator.to(device)
    
    # Split dataset into 90% Train, 10% Validation
    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True if device == "cuda" else False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=lr_g, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    
    # Loss functions
    adversarial_loss = nn.MSELoss()  # LSGAN Loss
    l1_loss = nn.L1Loss()            # Reconstruction Loss
    
    # Mixed precision scaler (AMP)
    use_amp = (device == "cuda")
    scaler_g = torch.cuda.amp.GradScaler(enabled=use_amp)
    scaler_d = torch.cuda.amp.GradScaler(enabled=use_amp)
    
    g_losses = []
    d_losses = []
    val_mses = []
    
    best_val_mse = float('inf')
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "best_generator.pth")
    
    print(f"Starting optimized training on {device} (AMP Enabled: {use_amp})")
    print(f"Training chunks: {train_size}, Validation chunks: {val_size}")
    
    for epoch in range(1, epochs + 1):
        generator.train()
        discriminator.train()
        
        running_g_loss = 0.0
        running_d_loss = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}")
        for i, (cipher_mags, clean_mags) in enumerate(pbar):
            cipher_mags = cipher_mags.to(device, non_blocking=True)
            clean_mags = clean_mags.to(device, non_blocking=True)
            
            # ---------------------
            #  Train Discriminator
            # ---------------------
            optimizer_d.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=use_amp):
                # Real magnitudes decision
                d_real_decision = discriminator(clean_mags)
                d_real_loss = adversarial_loss(d_real_decision, torch.ones_like(d_real_decision))
                
                # Decrypted magnitudes decision
                decrypted_mags = generator(cipher_mags)
                d_fake_decision = discriminator(decrypted_mags.detach())
                d_fake_loss = adversarial_loss(d_fake_decision, torch.zeros_like(d_fake_decision))
                
                # Total Discriminator Loss
                d_loss = 0.5 * (d_real_loss + d_fake_loss)
            
            scaler_d.scale(d_loss).backward()
            scaler_d.step(optimizer_d)
            scaler_d.update()
            
            # -----------------
            #  Train Generator
            # -----------------
            optimizer_g.zero_grad()
            
            with torch.cuda.amp.autocast(enabled=use_amp):
                # Adversarial loss
                g_fake_decision = discriminator(decrypted_mags)
                g_adv_loss = adversarial_loss(g_fake_decision, torch.ones_like(g_fake_decision))
                
                # Reconstruction Loss
                g_recon_loss = l1_loss(decrypted_mags, clean_mags)
                
                # Total Generator Loss
                g_loss = g_adv_loss + lambda_l1 * g_recon_loss
                
            scaler_g.scale(g_loss).backward()
            scaler_g.step(optimizer_g)
            scaler_g.update()
            
            # Track training losses
            running_g_loss += g_loss.item()
            running_d_loss += d_loss.item()
            
            pbar.set_postfix({
                "G_Loss": f"{g_loss.item():.2f}", 
                "D_Loss": f"{d_loss.item():.3f}",
                "Recon": f"{g_recon_loss.item():.4f}"
            })
            
        epoch_g_loss = running_g_loss / len(train_loader)
        epoch_d_loss = running_d_loss / len(train_loader)
        g_losses.append(epoch_g_loss)
        d_losses.append(epoch_d_loss)
        
        # ---------------------
        #  Validation Check
        # ---------------------
        generator.eval()
        running_val_mse = 0.0
        with torch.no_grad():
            for cipher_mags_val, clean_mags_val in val_loader:
                cipher_mags_val = cipher_mags_val.to(device, non_blocking=True)
                clean_mags_val = clean_mags_val.to(device, non_blocking=True)
                
                with torch.cuda.amp.autocast(enabled=use_amp):
                    val_decrypted = generator(cipher_mags_val)
                    val_mse = nn.MSELoss()(val_decrypted, clean_mags_val)
                    
                running_val_mse += val_mse.item()
                
        epoch_val_mse = running_val_mse / len(val_loader)
        val_mses.append(epoch_val_mse)
        
        print(f"Epoch {epoch} finished - G_Loss: {epoch_g_loss:.4f}, D_Loss: {epoch_d_loss:.4f}, Val_MSE: {epoch_val_mse:.6f}")
        
        # Save best generator checkpoint
        if epoch_val_mse < best_val_mse:
            best_val_mse = epoch_val_mse
            torch.save(generator.state_dict(), checkpoint_path)
            print(f"--> Saved best model checkpoint to {checkpoint_path} with Val_MSE: {epoch_val_mse:.6f}")
            
    # Load the best weights before returning
    if os.path.exists(checkpoint_path):
        generator.load_state_dict(torch.load(checkpoint_path))
        print("Loaded best generator weights.")
        
    return g_losses, d_losses, val_mses
