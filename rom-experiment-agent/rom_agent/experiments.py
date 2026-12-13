"""Budgeted POD + RBF kernel-ridge experiments with an untouched test set."""

import copy
import hashlib
import json
import math
import numbers
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import sklearn
from sklearn.decomposition import PCA
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler


def _atomic_text(path, text):
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


@contextmanager
def _file_lock(path):
    """Reject overlapping mutations and release the OS lock after a crash."""
    with path.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another operation is using this experiment session") from error
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError("Another operation is using this experiment session") from error
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _errors(prediction, truth):
    if not np.isfinite(prediction).all():
        raise ValueError("The fitted model produced nonfinite predictions")
    relative = np.linalg.norm(prediction - truth, axis=1) / np.maximum(
        np.linalg.norm(truth, axis=1), 1e-14
    )
    rmse = np.sqrt(np.mean((prediction - truth) ** 2, axis=1))
    return relative, rmse


class ExperimentSession:
    """Select a POD + RBF KRR surrogate using a fixed validation split.

    The selected configuration is refitted on all training snapshots before
    its final evaluation on the held-out test set.
    """

    def __init__(self, dataset: dict, output_dir: str | Path, budget: int = 10, seed: int = 42):
        if isinstance(budget, bool) or not isinstance(budget, numbers.Integral) or budget < 1:
            raise ValueError("Budget must be a positive integer")
        if isinstance(seed, bool) or not isinstance(seed, numbers.Integral):
            raise ValueError("Seed must be an integer")
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.budget = int(budget)
        self.seed = int(seed)
        self._thread_lock = threading.RLock()
        self._arrays = {}
        for key in ("params_train", "fields_train", "params_test", "fields_test"):
            array = np.array(dataset[key], dtype=np.float64, order="C", copy=True)
            if not np.isfinite(array).all():
                raise ValueError(f"Dataset contains nonfinite values in {key}")
            self._arrays[key] = array
        self._validate_arrays()
        self._metadata = copy.deepcopy(dataset.get("metadata", {}))
        order = np.argsort(self._arrays["params_train"], kind="stable")
        validation_mask = np.arange(order.size) % 5 == 4
        self._fit_indices = order[~validation_mask]
        self._validation_indices = order[validation_mask]
        self.max_rank = min(len(self._fit_indices), self._arrays["fields_train"].shape[1])
        digest = hashlib.sha256()
        for key, array in self._arrays.items():
            digest.update(key.encode("utf-8"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())
        digest.update(_json_text(self._metadata).encode("utf-8"))
        self._identity = {
            "dataset_sha256": digest.hexdigest(),
            "budget": self.budget,
            "seed": self.seed,
            "split": "sorted_parameters_every_fifth_validation_v1",
            "method": "POD+RBFKRR",
            "numpy_version": np.__version__,
            "sklearn_version": sklearn.__version__,
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._state_path = self.output_dir / "session.json"
        self._lock_path = self.output_dir / ".session.lock"
        with self._thread_lock, _file_lock(self._lock_path):
            if self._state_path.exists():
                self._read_state()
            else:
                self._write_state({"identity": self._identity, "trials": [], "final": None})

    def _validate_arrays(self):
        for split in ("train", "test"):
            params = self._arrays[f"params_{split}"]
            fields = self._arrays[f"fields_{split}"]
            if params.ndim != 1 or fields.ndim != 2 or len(params) != len(fields):
                raise ValueError(f"Invalid {split} parameter/field shapes")
            if len(params) == 0 or fields.shape[1] == 0:
                raise ValueError(f"The {split} dataset is empty")
            if len(np.unique(params)) != len(params):
                raise ValueError(f"The {split} parameters must be unique")
        if len(self._arrays["params_train"]) < 5:
            raise ValueError("At least five training samples are needed for validation")
        if self._arrays["fields_train"].shape[1] != self._arrays["fields_test"].shape[1]:
            raise ValueError("Training and test fields must have the same spatial dimension")
        if np.intersect1d(self._arrays["params_train"], self._arrays["params_test"]).size:
            raise ValueError("Training and test parameter sets must be disjoint")

    def _read_state(self):
        state = json.loads(self._state_path.read_text(encoding="utf-8"))
        if state.get("identity") != self._identity:
            raise ValueError("Output directory belongs to a different dataset or session configuration")
        return state

    def _write_state(self, state):
        _atomic_text(self._state_path, _json_text(state))

    def describe(self) -> dict:
        with self._thread_lock:
            state = self._read_state()
        params = self._arrays["params_train"]
        return {
            "method": "POD+RBFKRR",
            "dataset_kind": self._metadata.get("kind", "provided_arrays"),
            "synthetic": bool(self._metadata.get("synthetic", False)),
            "fit_samples": len(self._fit_indices),
            "validation_samples": len(self._validation_indices),
            "held_out_test_samples": len(self._arrays["params_test"]),
            "spatial_points": self._arrays["fields_train"].shape[1],
            "training_parameter_range": [float(params.min()), float(params.max())],
            "split_policy": "Every fifth sample after sorting training parameters is validation",
            "max_rank": self.max_rank,
            "budget": self.budget,
            "successful_trials": len(state["trials"]),
            "remaining_trials": self.budget - len(state["trials"]),
            "finished": state["final"] is not None,
        }

    def _config(self, rank, alpha, gamma):
        if isinstance(rank, bool) or not isinstance(rank, numbers.Integral):
            raise ValueError("Rank must be an integer")
        if not 1 <= rank <= self.max_rank:
            raise ValueError(f"Rank must be between 1 and {self.max_rank}")
        values = {}
        for name, value in (("alpha", alpha), ("gamma", gamma)):
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                raise ValueError(f"{name} must be a finite positive number")
            try:
                value = float(value)
            except OverflowError as exc:
                raise ValueError(f"{name} must be a finite positive number") from exc
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
            values[name] = float(value)
        return {"rank": int(rank), **values}

    def _predict(self, config, fitting_indices, prediction_params):
        params = self._arrays["params_train"][fitting_indices].reshape(-1, 1)
        fields = self._arrays["fields_train"][fitting_indices]
        pod = PCA(n_components=config["rank"], svd_solver="full")
        latent = pod.fit_transform(fields)
        scaler = StandardScaler().fit(params)
        regressor = KernelRidge(kernel="rbf", alpha=config["alpha"], gamma=config["gamma"])
        regressor.fit(scaler.transform(params), latent)
        predicted_latent = regressor.predict(scaler.transform(prediction_params.reshape(-1, 1)))
        return pod.inverse_transform(predicted_latent)

    def run_trial(self, rank: int, alpha: float, gamma: float) -> dict:
        config = self._config(rank, alpha, gamma)
        with self._thread_lock, _file_lock(self._lock_path):
            state = self._read_state()
            for trial in state["trials"]:
                if trial["config"] == config:
                    return copy.deepcopy(trial)
            if state["final"] is not None:
                raise RuntimeError("This session has finished")
            if len(state["trials"]) >= self.budget:
                raise RuntimeError("The successful-trial budget has been exhausted")
            started = time.perf_counter()
            prediction = self._predict(
                config, self._fit_indices, self._arrays["params_train"][self._validation_indices]
            )
            relative, rmse = _errors(prediction, self._arrays["fields_train"][self._validation_indices])
            trial = {
                "trial_id": f"trial-{len(state['trials']) + 1:03d}",
                "config": config,
                "validation_relative_l2": float(relative.mean()),
                "validation_rmse": float(rmse.mean()),
                "elapsed_seconds": time.perf_counter() - started,
            }
            state["trials"].append(trial)
            self._write_state(state)
            return copy.deepcopy(trial)

    def list_trials(self) -> list:
        with self._thread_lock:
            return copy.deepcopy(self._read_state()["trials"])

    def finish(self, trial_id: str) -> dict:
        with self._thread_lock, _file_lock(self._lock_path):
            state = self._read_state()
            if state["final"] is not None:
                if state["final"]["selected_trial_id"] != trial_id:
                    raise ValueError("The test set has already been evaluated for another trial")
                self._save_report(state["final"])
                return copy.deepcopy(state["final"])
            selected = next((trial for trial in state["trials"] if trial["trial_id"] == trial_id), None)
            if selected is None:
                raise ValueError(f"Unknown trial id: {trial_id}")
            started = time.perf_counter()
            all_training = np.arange(len(self._arrays["params_train"]))
            prediction = self._predict(selected["config"], all_training, self._arrays["params_test"])
            relative, rmse = _errors(prediction, self._arrays["fields_test"])
            report = {
                "method": "POD+RBFKRR",
                "method_source": "POD projection with parameter standardization and RBF kernel ridge regression",
                "selected_trial_id": trial_id,
                "selected_config": selected["config"],
                "validation_relative_l2": selected["validation_relative_l2"],
                "test_relative_l2": float(relative.mean()),
                "test_rmse": float(rmse.mean()),
                "final_fit_samples": len(all_training),
                "test_samples": len(relative),
                "refit_and_test_seconds": time.perf_counter() - started,
                "per_parameter_test": [
                    {"parameter": float(parameter), "relative_l2": float(error), "rmse": float(sample_rmse)}
                    for parameter, error, sample_rmse in zip(self._arrays["params_test"], relative, rmse)
                ],
                "session": self._identity,
                "dataset": self._metadata,
                "trials": state["trials"],
                "report_json": str(self.output_dir / "report.json"),
                "report_md": str(self.output_dir / "report.md"),
            }
            self._save_report(report)
            state["final"] = report
            self._write_state(state)
            return copy.deepcopy(report)

    def _save_report(self, report):
        _atomic_text(self.output_dir / "report.json", _json_text(report))
        kind = "合成演示数据" if self._metadata.get("synthetic", False) else "提供的数值模拟数据"
        config = report["selected_config"]
        lines = [
            "# ROM 实验报告", "",
            f"本次使用{kind}，方法为 POD + RBF Kernel Ridge Regression。",
            "先用 POD 表示流场，再用 RBF 核岭回归从标准化参数预测 POD 系数。", "",
            f"选择试验 `{report['selected_trial_id']}`，rank 为 {config['rank']}，"
            f"alpha 为 {config['alpha']:.6g}，gamma 为 {config['gamma']:.6g}。",
            f"验证集平均相对 L2 误差为 {report['validation_relative_l2']:.6g}。",
            f"选定参数后，使用全部 {report['final_fit_samples']} 个训练样本重新拟合，"
            f"在 {report['test_samples']} 个独立测试样本上的平均相对 L2 误差为 "
            f"{report['test_relative_l2']:.6g}，平均 RMSE 为 {report['test_rmse']:.6g}。", "",
            "| 测试参数 | 相对 L2 误差 | RMSE |",
            "| --- | --- | --- |",
        ]
        for row in report["per_parameter_test"]:
            lines.append(f"| {row['parameter']:.8g} | {row['relative_l2']:.6g} | {row['rmse']:.6g} |")
        lines.extend([
            "", "训练样本按参数排序后，每第五个样本固定作为验证集。"
            "POD 基与参数标准化在每次试验的拟合集上学习，测试结果在最终选择后计算。",
            "完整配置、数据来源、数据摘要及全部试验记录保存在 report.json。", "",
        ])
        _atomic_text(self.output_dir / "report.md", "\n".join(lines))
