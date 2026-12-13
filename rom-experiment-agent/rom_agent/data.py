"""Load fixed-time velocity fields for parameterized reduced-order models."""

import hashlib
from pathlib import Path

import numpy as np


TEST_PARAMETER_LABELS = ("2.55", "5.05", "7.55", "9.25", "9.45", "9.65", "9.85", "10.05")


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_cylinder(path: str | Path) -> dict:
    """Read 90 training and eight held-out cylinder snapshots from ``path``.

    ``path`` is the directory containing ``flow0.2e-4`` and ``flow 2.55e-4``.
    The loader keeps the u velocity component and validates node ordering and
    mesh topology before stacking fields. It never writes into the data source.
    """
    import meshio

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Cylinder data directory does not exist: {root}")

    training_labels = [f"{value / 10:.1f}" for value in range(2, 92)]
    rows = []
    for split, labels, prefix in (
        ("train", training_labels, "flow"),
        ("test", TEST_PARAMETER_LABELS, "flow "),
    ):
        for label in labels:
            file_path = root / f"{prefix}{label}e-4" / "circle-2d-drag_150.vtu"
            rows.append((split, float(label) * 1e-4, file_path))

    missing = [str(file_path) for _, _, file_path in rows if not file_path.is_file()]
    if missing:
        raise FileNotFoundError("Required snapshots are missing: " + ", ".join(missing))

    fields = {"train": [], "test": []}
    parameters = {"train": [], "test": []}
    manifest = []
    reference_points = None
    reference_cells = None
    for split, parameter, file_path in rows:
        mesh = meshio.read(file_path)
        points = np.asarray(mesh.points, dtype=np.float64)
        if points.ndim != 2 or points.shape[0] == 0 or not np.isfinite(points).all():
            raise ValueError(f"Invalid mesh coordinates in {file_path}")
        cells = [(block.type, np.asarray(block.data)) for block in mesh.cells]
        if reference_points is None:
            reference_points = points.copy()
            reference_cells = [(kind, indices.copy()) for kind, indices in cells]
        else:
            if points.shape != reference_points.shape or not np.allclose(
                points, reference_points, rtol=1e-10, atol=1e-12
            ):
                raise ValueError(f"Mesh coordinates or node ordering differ in {file_path}")
            if len(cells) != len(reference_cells) or any(
                kind != expected_kind or not np.array_equal(indices, expected_indices)
                for (kind, indices), (expected_kind, expected_indices)
                in zip(cells, reference_cells)
            ):
                raise ValueError(f"Mesh topology differs in {file_path}")

        if "Velocity" not in mesh.point_data:
            raise ValueError(f"Velocity point data is missing from {file_path}")
        velocity = np.asarray(mesh.point_data["Velocity"], dtype=np.float64)
        if velocity.ndim != 2 or velocity.shape[0] != points.shape[0] or velocity.shape[1] < 1:
            raise ValueError(f"Invalid Velocity shape in {file_path}")
        field = velocity[:, 0].copy()
        if not np.isfinite(field).all():
            raise ValueError(f"Nonfinite u velocity in {file_path}")
        fields[split].append(field)
        parameters[split].append(parameter)
        manifest.append({
            "split": split,
            "parameter": parameter,
            "path": str(file_path),
            "sha256": _sha256(file_path),
            "bytes": file_path.stat().st_size,
        })

    return {
        "params_train": np.asarray(parameters["train"], dtype=np.float64),
        "fields_train": np.stack(fields["train"]),
        "params_test": np.asarray(parameters["test"], dtype=np.float64),
        "fields_test": np.stack(fields["test"]),
        "metadata": {
            "kind": "cylinder_vtu",
            "name": "Cylinder fixed-time u-velocity snapshots",
            "synthetic": False,
            "schema_version": 1,
            "source_directory": str(root),
            "read_schema": {
                "format": "VTU",
                "filename": "circle-2d-drag_150.vtu",
                "point_data": "Velocity",
                "component": 0,
                "field_layout": "sample, spatial_node",
                "parameter_scale": 1e-4,
                "time_snapshots_per_parameter": 1,
                "dtype": "float64",
            },
            "points": int(reference_points.shape[0]),
            "cells": sum(int(len(indices)) for _, indices in reference_cells),
            "files": manifest,
        },
    }


def make_demo(seed: int = 42) -> dict:
    """Return a deterministic synthetic parameter-to-field problem."""
    generator = np.random.default_rng(seed)
    params_train = np.arange(2, 92, dtype=np.float64) * 1e-5
    params_test = np.asarray(TEST_PARAMETER_LABELS, dtype=np.float64) * 1e-4
    coordinates = np.linspace(0.0, 1.0, 128)

    def fields_at(parameters):
        mu = parameters[:, None] / 1e-3
        x = coordinates[None, :]
        fields = (
            1.0
            + 0.4 * mu * np.sin(2.0 * np.pi * x)
            + 0.25 * np.sin(3.0 * mu) * np.cos(4.0 * np.pi * x)
            + 0.2 * mu**2 * np.exp(-40.0 * (x - 0.6) ** 2)
            + 0.02 * np.sin(8.0 * np.pi * (x - 0.3 * mu))
        )
        return fields + generator.normal(0.0, 0.002, size=fields.shape)

    return {
        "params_train": params_train,
        "fields_train": fields_at(params_train),
        "params_test": params_test,
        "fields_test": fields_at(params_test),
        "metadata": {
            "kind": "synthetic_demo",
            "name": "Synthetic smooth parameter-to-field demo",
            "synthetic": True,
            "schema_version": 1,
            "seed": int(seed),
            "points": int(coordinates.size),
            "read_schema": {
                "field_layout": "sample, spatial_node",
                "time_snapshots_per_parameter": 1,
                "dtype": "float64",
                "noise_standard_deviation": 0.002,
            },
        },
    }
