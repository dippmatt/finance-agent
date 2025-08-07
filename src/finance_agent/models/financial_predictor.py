"""Financial prediction models using state-of-the-art architectures."""

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning import LightningModule, Trainer
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.preprocessing import StandardScaler
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from ..core.config import get_config
from ..core.exceptions import ModelError
from ..core.logger import get_logger

logger = get_logger(__name__)


class FinancialDataset(Dataset):
    """Dataset for financial time series data."""
    
    def __init__(self, 
                 financial_data: pd.DataFrame,
                 text_embeddings: Optional[np.ndarray] = None,
                 sequence_length: int = 60,
                 prediction_horizon: int = 1) -> None:
        self.financial_data = financial_data
        self.text_embeddings = text_embeddings
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon
        
        # Prepare features and targets
        self._prepare_data()
        
    def _prepare_data(self) -> None:
        """Prepare sequences for training."""
        # Financial features
        feature_columns = [
            "Open", "High", "Low", "Close", "Volume",
            "SMA_20", "SMA_50", "EMA_12", "EMA_26",
            "MACD", "RSI", "Volatility", "Return_1d"
        ]
        
        # Filter available columns
        available_columns = [col for col in feature_columns if col in self.financial_data.columns]
        
        if not available_columns:
            raise ModelError("No valid financial features found in data")
        
        # Normalize features
        self.scaler = StandardScaler()
        financial_features = self.scaler.fit_transform(
            self.financial_data[available_columns].fillna(0)
        )
        
        # Create sequences
        self.sequences = []
        self.targets = []
        
        for i in range(len(financial_features) - self.sequence_length - self.prediction_horizon + 1):
            # Financial sequence
            seq = financial_features[i:i + self.sequence_length]
            
            # Add text embeddings if available
            if self.text_embeddings is not None and i < len(self.text_embeddings):
                # Repeat text embedding for each time step
                text_emb = np.tile(self.text_embeddings[i], (self.sequence_length, 1))
                seq = np.concatenate([seq, text_emb], axis=1)
            
            self.sequences.append(seq)
            
            # Target (next day's close price change)
            current_close = self.financial_data.iloc[i + self.sequence_length - 1]["Close"]
            future_close = self.financial_data.iloc[i + self.sequence_length + self.prediction_horizon - 1]["Close"]
            target = (future_close - current_close) / current_close
            
            self.targets.append(target)
        
        self.sequences = np.array(self.sequences, dtype=np.float32)
        self.targets = np.array(self.targets, dtype=np.float32)
        
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.tensor(self.sequences[idx]), torch.tensor(self.targets[idx])


class PositionalEncoding(nn.Module):
    """Positional encoding for transformer models."""
    
    def __init__(self, d_model: int, max_len: int = 5000) -> None:
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0), :]


class TransformerPredictor(LightningModule):
    """Transformer-based financial prediction model."""
    
    def __init__(self, 
                 input_dim: int,
                 d_model: int = 512,
                 nhead: int = 8,
                 num_layers: int = 6,
                 dropout: float = 0.1,
                 learning_rate: float = 0.001) -> None:
        super().__init__()
        
        self.save_hyperparameters()
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output layers
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(d_model, d_model // 2)
        self.fc2 = nn.Linear(d_model // 2, 1)
        
        # Loss function
        self.criterion = nn.MSELoss()
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # Input projection
        x = self.input_projection(x)  # (batch, seq, d_model)
        
        # Add positional encoding
        x = x.transpose(0, 1)  # (seq, batch, d_model)
        x = self.pos_encoder(x)
        x = x.transpose(0, 1)  # (batch, seq, d_model)
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Use the last time step for prediction
        x = x[:, -1, :]  # (batch, d_model)
        
        # Output layers
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x.squeeze(-1)
    
    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step."""
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        
        self.log('train_loss', loss, prog_bar=True)
        return loss
    
    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Validation step."""
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        
        self.log('val_loss', loss, prog_bar=True)
        return loss
    
    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Configure optimizer."""
        return AdamW(self.parameters(), lr=self.hparams.learning_rate)


class LSTMPredictor(LightningModule):
    """LSTM-based financial prediction model."""
    
    def __init__(self,
                 input_dim: int,
                 hidden_size: int = 512,
                 num_layers: int = 3,
                 dropout: float = 0.1,
                 learning_rate: float = 0.001) -> None:
        super().__init__()
        
        self.save_hyperparameters()
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            batch_first=True
        )
        
        # Output layers
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc2 = nn.Linear(hidden_size // 2, 1)
        
        # Loss function
        self.criterion = nn.MSELoss()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        # LSTM forward
        lstm_out, _ = self.lstm(x)
        
        # Use the last time step
        x = lstm_out[:, -1, :]
        
        # Output layers
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        
        return x.squeeze(-1)
    
    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step."""
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        
        self.log('train_loss', loss, prog_bar=True)
        return loss
    
    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Validation step."""
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        
        self.log('val_loss', loss, prog_bar=True)
        return loss
    
    def configure_optimizers(self) -> torch.optim.Optimizer:
        """Configure optimizer."""
        return AdamW(self.parameters(), lr=self.hparams.learning_rate)


class FinancialPredictor:
    """High-level interface for financial prediction models."""
    
    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        self.config = config or get_config().models.financial_predictor
        self.model = None
        self.trainer = None
        
    def create_model(self, input_dim: int, architecture: str = "transformer") -> LightningModule:
        """Create the prediction model."""
        if architecture == "transformer":
            model = TransformerPredictor(
                input_dim=input_dim,
                d_model=self.config.get("hidden_size", 512),
                nhead=self.config.get("num_heads", 8),
                num_layers=self.config.get("num_layers", 6),
                dropout=self.config.get("dropout", 0.1),
                learning_rate=self.config.get("learning_rate", 0.001)
            )
        elif architecture == "lstm":
            model = LSTMPredictor(
                input_dim=input_dim,
                hidden_size=self.config.get("hidden_size", 512),
                num_layers=self.config.get("num_layers", 3),
                dropout=self.config.get("dropout", 0.1),
                learning_rate=self.config.get("learning_rate", 0.001)
            )
        else:
            raise ModelError(f"Unknown architecture: {architecture}")
        
        return model
    
    def prepare_data(self, 
                    financial_data: pd.DataFrame,
                    text_embeddings: Optional[np.ndarray] = None,
                    sequence_length: int = 60,
                    prediction_horizon: int = 1,
                    train_split: float = 0.8) -> Tuple[DataLoader, DataLoader]:
        """Prepare data loaders for training and validation."""
        try:
            # Create dataset
            dataset = FinancialDataset(
                financial_data=financial_data,
                text_embeddings=text_embeddings,
                sequence_length=sequence_length,
                prediction_horizon=prediction_horizon
            )
            
            # Split data
            train_size = int(len(dataset) * train_split)
            val_size = len(dataset) - train_size
            
            train_dataset = torch.utils.data.Subset(dataset, range(train_size))
            val_dataset = torch.utils.data.Subset(dataset, range(train_size, len(dataset)))
            
            # Create data loaders
            batch_size = self.config.get("batch_size", 32)
            
            train_loader = DataLoader(
                train_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=2
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=2
            )
            
            return train_loader, val_loader
            
        except Exception as e:
            raise ModelError(f"Failed to prepare data: {e}")
    
    def train(self, 
             train_loader: DataLoader,
             val_loader: DataLoader,
             architecture: str = "transformer") -> None:
        """Train the financial prediction model."""
        try:
            # Get input dimension from first batch
            sample_batch = next(iter(train_loader))
            input_dim = sample_batch[0].shape[-1]
            
            # Create model
            self.model = self.create_model(input_dim, architecture)
            
            # Setup trainer
            callbacks = [
                EarlyStopping(monitor='val_loss', patience=10, mode='min'),
                ModelCheckpoint(
                    monitor='val_loss',
                    mode='min',
                    save_top_k=1,
                    filename='best-financial-predictor'
                )
            ]
            
            self.trainer = Trainer(
                max_epochs=self.config.get("max_epochs", 100),
                callbacks=callbacks,
                accelerator='auto',
                devices='auto',
                log_every_n_steps=10
            )
            
            # Train model
            logger.info(f"Training {architecture} model...")
            self.trainer.fit(self.model, train_loader, val_loader)
            
            logger.info("Training completed successfully")
            
        except Exception as e:
            raise ModelError(f"Failed to train model: {e}")
    
    def predict(self, 
               financial_data: pd.DataFrame,
               text_embeddings: Optional[np.ndarray] = None,
               sequence_length: int = 60) -> np.ndarray:
        """Make predictions using the trained model."""
        try:
            if self.model is None:
                raise ModelError("Model not trained. Call train() first.")
            
            # Prepare data for prediction
            dataset = FinancialDataset(
                financial_data=financial_data,
                text_embeddings=text_embeddings,
                sequence_length=sequence_length,
                prediction_horizon=1
            )
            
            data_loader = DataLoader(dataset, batch_size=32, shuffle=False)
            
            # Make predictions
            self.model.eval()
            predictions = []
            
            with torch.no_grad():
                for batch in data_loader:
                    x, _ = batch
                    pred = self.model(x)
                    predictions.extend(pred.cpu().numpy())
            
            return np.array(predictions)
            
        except Exception as e:
            raise ModelError(f"Failed to make predictions: {e}")
    
    def evaluate(self, val_loader: DataLoader) -> Dict[str, float]:
        """Evaluate model performance."""
        try:
            if self.model is None:
                raise ModelError("Model not trained. Call train() first.")
            
            self.model.eval()
            total_loss = 0
            predictions = []
            targets = []
            
            with torch.no_grad():
                for batch in val_loader:
                    x, y = batch
                    pred = self.model(x)
                    loss = F.mse_loss(pred, y)
                    
                    total_loss += loss.item()
                    predictions.extend(pred.cpu().numpy())
                    targets.extend(y.cpu().numpy())
            
            predictions = np.array(predictions)
            targets = np.array(targets)
            
            # Calculate metrics
            mse = np.mean((predictions - targets) ** 2)
            mae = np.mean(np.abs(predictions - targets))
            
            # Directional accuracy
            pred_direction = np.sign(predictions)
            actual_direction = np.sign(targets)
            directional_accuracy = np.mean(pred_direction == actual_direction)
            
            metrics = {
                "mse": float(mse),
                "mae": float(mae),
                "rmse": float(np.sqrt(mse)),
                "directional_accuracy": float(directional_accuracy),
                "avg_loss": total_loss / len(val_loader)
            }
            
            logger.info(f"Model evaluation metrics: {metrics}")
            return metrics
            
        except Exception as e:
            raise ModelError(f"Failed to evaluate model: {e}")
    
    def save_model(self, path: str) -> None:
        """Save the trained model."""
        try:
            if self.model is None:
                raise ModelError("No model to save")
            
            torch.save(self.model.state_dict(), path)
            logger.info(f"Model saved to {path}")
            
        except Exception as e:
            raise ModelError(f"Failed to save model: {e}")
    
    def load_model(self, path: str, input_dim: int, architecture: str = "transformer") -> None:
        """Load a trained model."""
        try:
            self.model = self.create_model(input_dim, architecture)
            self.model.load_state_dict(torch.load(path))
            self.model.eval()
            
            logger.info(f"Model loaded from {path}")
            
        except Exception as e:
            raise ModelError(f"Failed to load model: {e}")