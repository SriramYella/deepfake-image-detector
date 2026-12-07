import os
import pickle
import matplotlib
# Use the non-interactive 'Agg' backend for matplotlib to prevent GUI thread conflicts on the server
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import tensorflow as tf
import tf_keras as keras
from tf_keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau, CSVLogger

from src.preprocess import DataLoader
from src.model_custom_cnn import build_custom_cnn
from src.model_transfer import build_transfer_model, unfreeze_for_finetuning

class Trainer:
    def __init__(self, model_name, config):
        self.model_name = model_name.lower()
        self.config = config
        
        # Ensure all logging and model directories exist
        os.makedirs(self.config.MODEL_SAVE_DIR, exist_ok=True)
        os.makedirs(self.config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.config.HISTORY_DIR, exist_ok=True)
        os.makedirs(self.config.LOG_DIR, exist_ok=True)

    def get_callbacks(self, phase):
        """
        Returns Keras callback configurations for checkpointing,
        early stopping, learning rate scheduling, and logs tracking.
        """
        checkpoint_path = os.path.join(
            self.config.CHECKPOINT_DIR, 
            f"{self.model_name}_phase{phase}_best.keras"
        )
        csv_log_path = os.path.join(
            self.config.LOG_DIR, 
            f"{self.model_name}_phase{phase}_log.csv"
        )
        
        callbacks = [
            ModelCheckpoint(
                filepath=checkpoint_path,
                monitor='val_accuracy',
                mode='max',
                save_best_only=True,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            CSVLogger(
                filename=csv_log_path,
                append=False
            )
        ]
        return callbacks

    def train(self):
        """
        Coordinates full two-phase model training pipeline.
        - Phase 1: Feature Extraction
        - Phase 2: Fine-Tuning (skipped for custom CNN)
        - Plots training metrics (Loss & Accuracy) on completion.
        """
        # Load fast tf.data datasets with prefetching
        loader = DataLoader(self.config)
        train_ds, valid_ds = loader.get_fast_datasets(model_name=self.model_name)
        train_ds = train_ds.repeat()
        valid_ds = valid_ds.repeat()
        class_weights = {0: 1.0, 1: 1.0}

        # ------------------ PHASE 1: Feature Extraction ------------------
        print(f"--- Starting Phase 1 Training for {self.model_name} ---")
        if self.model_name == "custom_cnn":
            model = build_custom_cnn(input_shape=(224, 224, 3))
        else:
            model = build_transfer_model(self.model_name, self.config)

        callbacks_p1 = self.get_callbacks(phase=1)

        # Fit Phase 1
        history_p1 = model.fit(
            train_ds,
            validation_data=valid_ds,
            epochs=self.config.PHASE1_EPOCHS,
            steps_per_epoch=getattr(self.config, 'STEPS_PER_EPOCH', None),
            validation_steps=getattr(self.config, 'VALIDATION_STEPS', None),
            class_weight=class_weights,
            callbacks=callbacks_p1,
            verbose=1
        )
        
        # Save Phase 1 history
        h1_path = os.path.join(self.config.HISTORY_DIR, f"{self.model_name}_phase1_history.pkl")
        with open(h1_path, 'wb') as f:
            pickle.dump(history_p1.history, f)
            
        p1_model_path = os.path.join(self.config.MODEL_SAVE_DIR, f"{self.model_name}_phase1.keras")
        model.save(p1_model_path)
        
        history_dict = {k: list(v) for k, v in history_p1.history.items()}
        final_model_path = p1_model_path

        # ------------------ PHASE 2: Fine-Tuning ------------------
        if self.model_name != "custom_cnn":
            print(f"--- Starting Phase 2 Fine-Tuning for {self.model_name} ---")
            
            # Unfreeze top layers
            model = unfreeze_for_finetuning(
                model, 
                self.config.FINE_TUNE_LAYERS, 
                self.config.FINE_TUNE_LR
            )
            
            callbacks_p2 = self.get_callbacks(phase=2)
            
            # Fit Phase 2
            history_p2 = model.fit(
                train_ds,
                validation_data=valid_ds,
                epochs=self.config.PHASE2_EPOCHS,
                steps_per_epoch=getattr(self.config, 'STEPS_PER_EPOCH', None),
                validation_steps=getattr(self.config, 'VALIDATION_STEPS', None),
                class_weight=class_weights,
                callbacks=callbacks_p2,
                verbose=1
            )
            
            # Save Phase 2 history
            h2_path = os.path.join(self.config.HISTORY_DIR, f"{self.model_name}_phase2_history.pkl")
            with open(h2_path, 'wb') as f:
                pickle.dump(history_p2.history, f)
                
            p2_model_path = os.path.join(self.config.MODEL_SAVE_DIR, f"{self.model_name}_final.keras")
            model.save(p2_model_path)
            final_model_path = p2_model_path
            
            # Merge training histories
            for key in history_dict.keys():
                if key in history_p2.history:
                    history_dict[key].extend(history_p2.history[key])
        else:
            # For custom CNN, create a duplicate alias for consistent file loading
            final_cnn_path = os.path.join(self.config.MODEL_SAVE_DIR, f"{self.model_name}_final.keras")
            model.save(final_cnn_path)
            final_model_path = final_cnn_path

        # Generate and save metrics curves
        self.plot_curves(history_dict, self.model_name)
        print(f"--- Training Completed. Final model saved to {final_model_path} ---")
        return final_model_path

    def plot_curves(self, history_dict, model_name):
        """
        Plots accuracy and loss curves using the Warm Charcoal & Sand palette
        and saves it to the models/ directory.
        """
        plt.rcParams.update({
            'figure.facecolor': '#141311',
            'axes.facecolor': '#211F1B',
            'axes.edgecolor': '#332F29',
            'axes.labelcolor': '#BDB5A8',
            'text.color': '#F2EDE4',
            'xtick.color': '#948D82',
            'ytick.color': '#948D82',
            'grid.color': '#332F29',
        })
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        epochs_range = range(1, len(history_dict['accuracy']) + 1)

        # Accuracy Plot
        ax1.plot(epochs_range, history_dict['accuracy'], label='Train Accuracy', color='#C7B69B', linewidth=2)
        if 'val_accuracy' in history_dict:
            ax1.plot(epochs_range, history_dict['val_accuracy'], label='Val Accuracy', color='#93A08A', linewidth=2, linestyle='--')
        ax1.set_title(f'{model_name.upper()} · Accuracy', fontsize=12, fontweight='bold', pad=10)
        ax1.set_xlabel('Epochs')
        ax1.set_ylabel('Accuracy')
        ax1.legend(loc='lower right', facecolor='#191815', edgecolor='#332F29')
        ax1.grid(True, linestyle='--', alpha=0.4)

        # Loss Plot
        ax2.plot(epochs_range, history_dict['loss'], label='Train Loss', color='#B85C55', linewidth=2)
        if 'val_loss' in history_dict:
            ax2.plot(epochs_range, history_dict['val_loss'], label='Val Loss', color='#C9A15A', linewidth=2, linestyle='--')
        ax2.set_title(f'{model_name.upper()} · Loss', fontsize=12, fontweight='bold', pad=10)
        ax2.set_xlabel('Epochs')
        ax2.set_ylabel('Loss')
        ax2.legend(loc='upper right', facecolor='#191815', edgecolor='#332F29')
        ax2.grid(True, linestyle='--', alpha=0.4)

        plt.tight_layout()
        curves_path = os.path.join(self.config.MODEL_SAVE_DIR, f"{model_name}_curves.png")
        plt.savefig(curves_path, dpi=150, bbox_inches='tight', facecolor='#141311')
        plt.close()
