"""
Training pipeline for deep learning models.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from pathlib import Path
from typing import Optional, Dict, List, Callable
import time
from tqdm import tqdm

from ..config import LSTMAutoEncoderConfig, LSTMVAEConfig, MODELS_DIR
from ..utils import EarlyStopping, AverageMeter, save_checkpoint, format_time
from .lstm_vae import vae_loss_function


class Trainer:
    """
    Trainer for LSTM Autoencoder and VAE models.
    """
    
    def __init__(
        self,
        model: nn.Module,
        config,
        device: torch.device,
        model_type: str = "autoencoder"
    ):
        """
        Initialize trainer.
        
        Args:
            model: PyTorch model
            config: Model configuration (LSTMAutoEncoderConfig or LSTMVAEConfig)
            device: Device to train on
            model_type: Type of model ("autoencoder" or "vae")
        """
        self.model = model
        self.config = config
        self.device = device
        self.model_type = model_type
        
        # Optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay
        )
        
        # Learning rate scheduler
        self.scheduler = None
        if config.use_scheduler:
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode='min',
                factor=config.scheduler_factor,
                patience=config.scheduler_patience,
                min_lr=config.scheduler_min_lr
            )
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config.patience,
            min_delta=config.min_delta,
            mode='min',
            verbose=True
        )
        
        # Training history
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'learning_rates': []
        }
        
        if model_type == "vae":
            self.history['train_recon_loss'] = []
            self.history['train_kl_loss'] = []
            self.history['val_recon_loss'] = []
            self.history['val_kl_loss'] = []
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        
    def train_epoch(
        self,
        train_loader: DataLoader,
        epoch: int,
        beta: float = 1.0
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            train_loader: Training data loader
            epoch: Current epoch number
            beta: Beta parameter for VAE (KL weight)
            
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        
        loss_meter = AverageMeter()
        if self.model_type == "vae":
            recon_loss_meter = AverageMeter()
            kl_loss_meter = AverageMeter()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Get data
            if isinstance(batch, (list, tuple)):
                x = batch[0].to(self.device)
            else:
                x = batch.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            
            if self.model_type == "autoencoder":
                reconstruction, _ = self.model(x)
                loss = nn.MSELoss()(reconstruction, x)
            else:  # VAE
                reconstruction, mu, logvar = self.model(x)
                loss, recon_loss, kl_loss = vae_loss_function(
                    x, reconstruction, mu, logvar, beta
                )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Update metrics
            loss_meter.update(loss.item(), x.size(0))
            
            if self.model_type == "vae":
                recon_loss_meter.update(recon_loss.item(), x.size(0))
                kl_loss_meter.update(kl_loss.item(), x.size(0))
                pbar.set_postfix({
                    'loss': f'{loss_meter.avg:.4f}',
                    'recon': f'{recon_loss_meter.avg:.4f}',
                    'kl': f'{kl_loss_meter.avg:.4f}'
                })
            else:
                pbar.set_postfix({'loss': f'{loss_meter.avg:.4f}'})
        
        metrics = {'loss': loss_meter.avg}
        if self.model_type == "vae":
            metrics['recon_loss'] = recon_loss_meter.avg
            metrics['kl_loss'] = kl_loss_meter.avg
        
        return metrics
    
    def validate(
        self,
        val_loader: DataLoader,
        beta: float = 1.0
    ) -> Dict[str, float]:
        """
        Validate the model.
        
        Args:
            val_loader: Validation data loader
            beta: Beta parameter for VAE (KL weight)
            
        Returns:
            Dictionary of validation metrics
        """
        self.model.eval()
        
        loss_meter = AverageMeter()
        if self.model_type == "vae":
            recon_loss_meter = AverageMeter()
            kl_loss_meter = AverageMeter()
        
        with torch.no_grad():
            for batch in val_loader:
                # Get data
                if isinstance(batch, (list, tuple)):
                    x = batch[0].to(self.device)
                else:
                    x = batch.to(self.device)
                
                # Forward pass
                if self.model_type == "autoencoder":
                    reconstruction, _ = self.model(x)
                    loss = nn.MSELoss()(reconstruction, x)
                else:  # VAE
                    reconstruction, mu, logvar = self.model(x)
                    loss, recon_loss, kl_loss = vae_loss_function(
                        x, reconstruction, mu, logvar, beta
                    )
                
                # Update metrics
                loss_meter.update(loss.item(), x.size(0))
                
                if self.model_type == "vae":
                    recon_loss_meter.update(recon_loss.item(), x.size(0))
                    kl_loss_meter.update(kl_loss.item(), x.size(0))
        
        metrics = {'loss': loss_meter.avg}
        if self.model_type == "vae":
            metrics['recon_loss'] = recon_loss_meter.avg
            metrics['kl_loss'] = kl_loss_meter.avg
        
        return metrics
    
    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        num_epochs: Optional[int] = None,
        save_dir: Optional[Path] = None,
        model_name: str = "model"
    ) -> Dict[str, List[float]]:
        """
        Train the model.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            num_epochs: Number of epochs (if None, use config)
            save_dir: Directory to save checkpoints
            model_name: Name for saved model files
            
        Returns:
            Training history
        """
        if num_epochs is None:
            num_epochs = self.config.num_epochs
        
        if save_dir is None:
            save_dir = MODELS_DIR
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        print("=" * 80)
        print(f"Training {model_name}")
        print("=" * 80)
        print(f"Device: {self.device}")
        print(f"Epochs: {num_epochs}")
        print(f"Batch size: {self.config.batch_size}")
        print(f"Learning rate: {self.config.learning_rate}")
        print(f"Model type: {self.model_type}")
        print("=" * 80)
        
        start_time = time.time()
        
        for epoch in range(1, num_epochs + 1):
            # Calculate beta for VAE (beta annealing)
            beta = 1.0
            if self.model_type == "vae" and self.config.beta_annealing:
                if epoch <= self.config.beta_annealing_epochs:
                    beta = self.config.beta_start + \
                           (self.config.beta_end - self.config.beta_start) * \
                           (epoch / self.config.beta_annealing_epochs)
                else:
                    beta = self.config.beta_end
            
            # Train
            train_metrics = self.train_epoch(train_loader, epoch, beta)
            
            # Validate
            val_metrics = None
            if val_loader is not None:
                val_metrics = self.validate(val_loader, beta)
            
            # Update history
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['learning_rates'].append(self.optimizer.param_groups[0]['lr'])
            
            if self.model_type == "vae":
                self.history['train_recon_loss'].append(train_metrics['recon_loss'])
                self.history['train_kl_loss'].append(train_metrics['kl_loss'])
            
            if val_metrics is not None:
                self.history['val_loss'].append(val_metrics['loss'])
                if self.model_type == "vae":
                    self.history['val_recon_loss'].append(val_metrics['recon_loss'])
                    self.history['val_kl_loss'].append(val_metrics['kl_loss'])
            
            # Print epoch summary
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train Loss: {train_metrics['loss']:.4f}")
            if self.model_type == "vae":
                print(f"  Recon: {train_metrics['recon_loss']:.4f}, KL: {train_metrics['kl_loss']:.4f}, Beta: {beta:.4f}")
            
            if val_metrics is not None:
                print(f"Val Loss: {val_metrics['loss']:.4f}")
                if self.model_type == "vae":
                    print(f"  Recon: {val_metrics['recon_loss']:.4f}, KL: {val_metrics['kl_loss']:.4f}")
            
            # Learning rate scheduling
            if self.scheduler is not None and val_metrics is not None:
                self.scheduler.step(val_metrics['loss'])
            
            # Save best model
            current_val_loss = val_metrics['loss'] if val_metrics is not None else train_metrics['loss']
            
            if current_val_loss < self.best_val_loss:
                self.best_val_loss = current_val_loss
                self.best_epoch = epoch
                
                if self.config.save_best_only:
                    best_path = save_dir / f"{model_name}_best.pth"
                    save_checkpoint(
                        self.model,
                        self.optimizer,
                        epoch,
                        current_val_loss,
                        best_path,
                        history=self.history
                    )
                    print(f"Saved best model to {best_path}")
            
            # Save checkpoint periodically
            if not self.config.save_best_only and epoch % self.config.checkpoint_frequency == 0:
                checkpoint_path = save_dir / f"{model_name}_epoch_{epoch}.pth"
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    current_val_loss,
                    checkpoint_path,
                    history=self.history
                )
            
            # Early stopping
            if val_metrics is not None:
                if self.early_stopping(val_metrics['loss'], epoch):
                    print(f"\nEarly stopping triggered at epoch {epoch}")
                    print(f"Best epoch: {self.best_epoch} with val loss: {self.best_val_loss:.4f}")
                    break
        
        # Training complete
        total_time = time.time() - start_time
        print("\n" + "=" * 80)
        print("Training Complete!")
        print(f"Total time: {format_time(total_time)}")
        print(f"Best epoch: {self.best_epoch}")
        print(f"Best val loss: {self.best_val_loss:.4f}")
        print("=" * 80)
        
        # Save final model
        final_path = save_dir / f"{model_name}_final.pth"
        save_checkpoint(
            self.model,
            self.optimizer,
            epoch,
            current_val_loss,
            final_path,
            history=self.history
        )
        print(f"Saved final model to {final_path}")
        
        return self.history
