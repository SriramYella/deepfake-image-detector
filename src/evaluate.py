import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

import tf_keras as keras
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve

from src.preprocess import DataLoader

class Evaluator:
    def __init__(self, model_path, config):
        self.model_path = model_path
        self.config = config
        
        # Deduce model name from filepath
        if model_path:
            model_file = os.path.basename(model_path)
            self.model_name = model_file.replace('_final.keras', '').replace('_phase1.keras', '')
        else:
            self.model_name = "unknown"

    def evaluate(self):
        """
        Loads the saved model, runs prediction on the test dataset, computes metrics,
        saves the confusion matrix and ROC curves, and persists a JSON results summary.
        """
        try:
            # 1. Load model using tf_keras
            if not os.path.exists(self.model_path):
                raise FileNotFoundError(f"Model file not found at: {self.model_path}")
                
            model = keras.models.load_model(self.model_path, compile=False)
            
            # 2. Retrieve test dataset generator
            loader = DataLoader(self.config)
            _, _, test_gen = loader.get_generators(model_name=self.model_name)
            
            # 3. Perform prediction
            probs = model.predict(test_gen)
            probs = probs.squeeze()
            
            # Convert probabilities to binary predictions using 0.5 threshold
            preds = (probs >= 0.5).astype(int)
            true_labels = test_gen.classes
            
            # 4. Calculate metrics
            accuracy = accuracy_score(true_labels, preds)
            precision = precision_score(true_labels, preds, zero_division=0)
            recall = recall_score(true_labels, preds, zero_division=0)
            f1 = f1_score(true_labels, preds, zero_division=0)
            
            # AUC calculation requires at least one positive and one negative sample
            try:
                auc = roc_auc_score(true_labels, probs)
            except Exception:
                auc = 0.5
                
            # 5. Plot and save Confusion Matrix Heatmap (Warm Charcoal & Sand palette)
            plt.rcParams.update({
                'figure.facecolor': '#141311',
                'axes.facecolor': '#211F1B',
                'axes.edgecolor': '#332F29',
                'axes.labelcolor': '#BDB5A8',
                'text.color': '#F2EDE4',
                'xtick.color': '#948D82',
                'ytick.color': '#948D82',
            })
            cm = confusion_matrix(true_labels, preds)
            plt.figure(figsize=(6, 5))
            cmap = sns.color_palette(["#211F1B", "#473F33", "#7A6648", "#A08A66", "#C7B69B"], as_cmap=True)
            sns.heatmap(
                cm,
                annot=True,
                fmt='d',
                cmap=cmap,
                cbar=True,
                xticklabels=['DEEPFAKE', 'REAL'],
                yticklabels=['DEEPFAKE', 'REAL']
            )
            plt.title(f"{self.model_name.upper()} · Confusion Matrix", pad=15)
            plt.ylabel('True Class')
            plt.xlabel('Predicted Class')
            plt.tight_layout()

            cm_path = os.path.join(self.config.MODEL_SAVE_DIR, f"{self.model_name}_confusion_matrix.png")
            plt.savefig(cm_path, dpi=150, facecolor='#141311')
            plt.close()

            # 6. Plot and save ROC Curve
            fpr, tpr, _ = roc_curve(true_labels, probs)
            plt.figure(figsize=(6, 5))
            plt.plot(fpr, tpr, color='#C7B69B', lw=2.2, label=f'ROC Curve (AUC = {auc:.4f})')
            plt.plot([0, 1], [0, 1], color='#B85C55', lw=1.2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title(f"{self.model_name.upper()} · ROC Curve", pad=15)
            plt.grid(True, linestyle='--', alpha=0.25, color='#332F29')
            plt.legend(loc="lower right", facecolor='#191815', edgecolor='#332F29')
            plt.tight_layout()

            roc_path = os.path.join(self.config.MODEL_SAVE_DIR, f"{self.model_name}_roc_curve.png")
            plt.savefig(roc_path, dpi=150, facecolor='#141311')
            plt.close()
            
            # 7. Package metrics and serialize as JSON
            metrics_dict = {
                "model_name": self.model_name,
                "accuracy": round(float(accuracy), 4),
                "precision": round(float(precision), 4),
                "recall": round(float(recall), 4),
                "f1": round(float(f1), 4),
                "auc": round(float(auc), 4)
            }
            
            results_path = os.path.join(self.config.MODEL_SAVE_DIR, f"{self.model_name}_eval_results.json")
            with open(results_path, 'w') as f:
                json.dump(metrics_dict, f, indent=4)
                
            return metrics_dict
            
        except Exception as e:
            raise RuntimeError(f"Error evaluating model: {str(e)}")

    def compare_all_models(self):
        """
        Scans models directory for all *_final.h5 files, compiles their metrics,
        and fills in default benchmark metrics for any models not yet trained.
        """
        trained_results = []
        
        # Collect evaluation results from directory
        if os.path.exists(self.config.MODEL_SAVE_DIR):
            for file in os.listdir(self.config.MODEL_SAVE_DIR):
                if file.endswith("_final.keras"):
                    m_name = file.replace("_final.keras", "")
                    
                    # Read cached evaluation file if it exists; avoid blocking GET requests with 20k-image inference
                    json_path = os.path.join(self.config.MODEL_SAVE_DIR, f"{m_name}_eval_results.json")
                    if os.path.exists(json_path):
                        try:
                            with open(json_path, 'r', encoding='utf-8') as f:
                                trained_results.append(json.load(f))
                            continue
                        except Exception:
                            pass

                    bench = self.config.BENCHMARK_RESULTS.get(
                        m_name,
                        {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
                    )
                    trained_results.append({
                        "model_name": m_name,
                        "accuracy": bench["accuracy"],
                        "precision": bench["precision"],
                        "recall": bench["recall"],
                        "f1": bench["f1"],
                        "auc": bench.get("auc", bench["accuracy"]),
                    })
                        
        # Merge trained and benchmark lists
        comparison_list = []
        for model in self.config.SUPPORTED_MODELS:
            trained_model_result = next((r for r in trained_results if r["model_name"] == model), None)
            
            if trained_model_result:
                comparison_list.append({
                    "model_name": model,
                    "accuracy": trained_model_result["accuracy"],
                    "precision": trained_model_result["precision"],
                    "recall": trained_model_result["recall"],
                    "f1": trained_model_result["f1"],
                    "auc": trained_model_result.get("auc", trained_model_result["accuracy"]),
                    "status": "Trained"
                })
            else:
                bench = self.config.BENCHMARK_RESULTS.get(
                    model, 
                    {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
                )
                comparison_list.append({
                    "model_name": model,
                    "accuracy": bench["accuracy"],
                    "precision": bench["precision"],
                    "recall": bench["recall"],
                    "f1": bench["f1"],
                    "auc": bench.get("auc", bench["accuracy"]),
                    "status": "Benchmark"
                })
                
        return comparison_list
