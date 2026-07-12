import torch
import torch.nn as nn

class SpeechGeneratorTransformer(nn.Module):
    def __init__(self, input_dim=12500, band_size=50, hidden_dim=256, num_layers=4, num_heads=8):
        super().__init__()
        assert input_dim % band_size == 0, "input_dim must be divisible by band_size"
        self.band_size = band_size
        self.num_bands = input_dim // band_size
        
        # Band projection
        self.input_projection = nn.Linear(band_size, hidden_dim)
        
        # Positional Encoding for bands
        self.pos_embedding = nn.Parameter(torch.zeros(1, self.num_bands, hidden_dim))
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            activation='gelu',
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(hidden_dim, band_size)
        
        # Deep residual MLP block
        self.mlp_residual = nn.Sequential(
            nn.Linear(input_dim, 2048),
            nn.LayerNorm(2048),
            nn.ReLU(),
            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(),
            nn.Linear(1024, input_dim)
        )
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # 1. Reshape to bands: (batch, num_bands, band_size)
        bands = x.view(batch_size, self.num_bands, self.band_size)
        
        # 2. Project bands to hidden dimension and add positional encoding
        h = self.input_projection(bands) + self.pos_embedding
        
        # 3. Pass through Transformer Encoder
        h = self.transformer_encoder(h)
        
        # 4. Project back and flatten
        out_bands = self.output_projection(h)
        out_flat = out_bands.view(batch_size, -1)
        
        # 5. Add Deep Residual MLP output and original input
        residual = self.mlp_residual(x)
        output = out_flat + residual + x
        
        # Magnitude spectrogram must be non-negative
        return torch.clamp(output, min=0.0)


class SpeechDiscriminator1D(nn.Module):
    def __init__(self, input_dim=12500):
        super().__init__()
        
        # Strided 1D convolutions to capture spectral shapes
        self.conv = nn.Sequential(
            # Input: (batch, 1, 12500)
            nn.Conv1d(1, 32, kernel_size=15, stride=4, padding=7),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv1d(32, 64, kernel_size=15, stride=4, padding=7),
            nn.InstanceNorm1d(64),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv1d(64, 128, kernel_size=15, stride=4, padding=7),
            nn.InstanceNorm1d(128),
            nn.LeakyReLU(0.2, inplace=True),
            
            nn.Conv1d(128, 256, kernel_size=15, stride=4, padding=7),
            nn.InstanceNorm1d(256),
            nn.LeakyReLU(0.2, inplace=True),
        )
        
        # Compute flat features size dynamically to prevent mismatch errors
        with torch.no_grad():
            dummy = torch.zeros(1, 1, input_dim)
            dummy_out = self.conv(dummy)
            self.flat_features = dummy_out.numel()
            
        self.fc = nn.Sequential(
            nn.Linear(self.flat_features, 256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Linear(256, 1)
        )
        
    def forward(self, x):
        # x: (batch_size, input_dim)
        x = x.unsqueeze(1) # shape: (batch_size, 1, input_dim)
        features = self.conv(x)
        features_flat = features.view(x.size(0), -1)
        return self.fc(features_flat)
