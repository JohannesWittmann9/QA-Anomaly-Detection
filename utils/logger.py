import platform
import uuid
from typing import Dict, Any
import json
from pathlib import Path
import time
from datetime import datetime
import psutil
import traceback
try:
    import torch
    from cpuinfo import cpuinfo
except ImportError:
    torch = None
    cpuinfo = None
from enum import Enum


def _get_device_info() -> Dict[str, Any]:
    """
    Sammle grundlegende System- und Hardwareinformationen.

    Returns:
        Dict[str, Any]: Dictionary mit den Eigenschaften.
    """
    info: Dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "cpu_frequency_mhz": psutil.cpu_freq().max if psutil.cpu_freq() else None,
        "total_memory_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
    }
    if cpuinfo:
        info["processor"] = cpuinfo.get_cpu_info().get('brand_raw', 'Unknown Processor')
    if torch:
        info["torch_gpu_available"] = torch.cuda.is_available()
        info["torch_num_threads"] = torch.get_num_threads()
    return info


class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, Enum):
            return obj.name
        if torch and torch.is_tensor(obj):
            return obj.cpu().detach().numpy().tolist()
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)


class Logger:
    """
    Loggt Konfiguration, Systeminfo, Metriken und Checkpoints.
    """
    def __init__(self, log_dir: str, experiment_name: str) -> None:
        self.experiment_id = uuid.uuid4().hex.upper()
        self.experiment_name = experiment_name  # Add this line
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / f"{self.experiment_name}.json"
        
        self.log: Dict[str, Any] = {
            "id": self.experiment_id,
            "experiment": experiment_name,
            "log_created": datetime.now().isoformat(),
            "system_info": _get_device_info()
        }

    def _save(self) -> None:
        """Speichert die Log-Daten als JSON."""
        with open(self.log_path, 'w') as f:
            json.dump(self.log, f, indent=2, cls=CustomJSONEncoder)

    def log_config(self, config: Dict[str, Any]) -> None:
        """Loggt die Experiment-Konfiguration."""
        self.log["config"] = config
        self._save()

    def log_model_summary(self, model: Any) -> None:
        """Loggt die Modell-Architektur und Parameter (falls vorhanden)."""
        try:
            total = sum(p.numel() for p in model.parameters())
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            arch = str(model)
        except Exception:
            total = None
            trainable = None
            arch = str(model)
        self.log["model"] = {
            "total_params": total,
            "trainable_params": trainable,
            "architecture": arch
        }
        self._save()

    def log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """Loggt Metriken für einen Trainings-/Processing-Schritt."""
        if "train" not in self.log:
            self.log["train"] = []
        entry = next((e for e in self.log["train"] if e.get("epoch") == epoch), None)
        data = {"epoch": epoch, "timestamp": datetime.now().isoformat(), **metrics}
        if entry:
            entry.update(data)
        else:
            self.log["train"].append(data)
        self._save()

    def log_test(self, metrics: Dict[str, Any]) -> None:
        """Loggt Endergebnis-Metriken (z.B. Anomalie-Detection-Performance)."""
        self.log["test"] = {"timestamp":  datetime.now().isoformat(), **metrics}
        self._save()

    def log_checkpoints_metadata(self, metadata: Dict[str, Any], keep_last_k: int = 5) -> None:
        """
        Loggt Metadaten zu Checkpoints (z.B. Pfad, Epoch, Metriken).
        """
        if "checkpoints" not in self.log:
            self.log["checkpoints"] = []
        lst = self.log["checkpoints"]

        idx = next((i for i, e in enumerate(lst) if e.get("path") == metadata.get("path")), None)
        if idx is not None:
            lst[idx] = metadata
        else:
            lst.append(metadata)

        self.log["checkpoints"] = lst[-keep_last_k:]
        self._save()

    def log_epoch(self, epoch: int, metrics: Dict[str, Any]) -> None:
        if "epochs" not in self.log:
            self.log["epochs"] = {}
        self.log["epochs"][str(epoch)] = metrics
        self._save()

    def log_test(self, metrics: Dict[str, Any]) -> None:
        """Log test metrics."""
        self.log["test_metrics"] = metrics
        self._save()

    def log_error(self, error: Exception, context: Dict[str, Any] = None) -> None:
        """
        Loggt einen Absturz mit Stack-Trace und Kontext.
        """
        if "errors" not in self.log:
            self.log["errors"] = []
        error_entry = {
            "timestamp": datetime.now().isoformat(),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "stack_trace": traceback.format_exc(),
            "context": context or {}
        }
        self.log["errors"].append(error_entry)
        self._save()