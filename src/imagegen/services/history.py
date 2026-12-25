"""History querying, side-by-side run diff, and deterministic reproduction."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from imagegen.contracts import Category, GenerationResult, ModelId, ProfileId, TelemetrySnapshot
from imagegen.metrics import compute_ssim
from imagegen.services.synthesis import SynthesisService
from imagegen.storage import AuditRepo, RunFilter, RunRepo, TelemetryRepo

DEFAULT_SSIM_REPRO_MIN = 0.999


@dataclass
class RunDiffResult:
    """Comparison between two stored generation runs."""

    run_id_a: str
    run_id_b: str
    image_a_path: str | None
    image_b_path: str | None
    ssim: float | None
    changed_params: list[dict[str, object]]
    metric_deltas: list[dict[str, object]]


@dataclass
class ReproduceResult:
    """Outcome of re-running a stored GenerationRequest and comparing outputs."""

    original_run_id: str
    new_run_id: str
    original_image_path: str | None
    new_image_path: str | None
    original_sha256: str | None
    new_sha256: str | None
    exact_match: bool
    ssim: float | None
    passes_repro_tolerance: bool
    summary: str


def _primary_telemetry(snapshots: list[TelemetrySnapshot]) -> TelemetrySnapshot | None:
    if not snapshots:
        return None
    for snap in snapshots:
        if snap.stage in ("generate", "infer"):
            return snap
    return snapshots[-1]


def _load_rgb(path_str: str | None) -> Image.Image | None:
    if not path_str:
        return None
    path = Path(path_str)
    if not path.is_file():
        return None
    with Image.open(path) as im:
        return im.convert("RGB")


class HistoryService:
    """Queries run history, diffs pairs of runs, and reproduces saved requests."""

    def __init__(
        self,
        *,
        run_repo: RunRepo,
        telemetry_repo: TelemetryRepo,
        audit_repo: AuditRepo,
        synthesis: SynthesisService,
        thresholds: dict[str, Any] | None = None,
    ) -> None:
        self._run_repo = run_repo
        self._telemetry_repo = telemetry_repo
        self._audit_repo = audit_repo
        self._synthesis = synthesis
        tol = (thresholds or {}).get("tolerances", {})
        self._ssim_repro_min = float(tol.get("ssim_repro_min", DEFAULT_SSIM_REPRO_MIN))

    def query_runs(
        self,
        filters: RunFilter | None = None,
        *,
        limit: int = 200,
    ) -> list[GenerationResult]:
        """Return matching GenerationResult items newest first."""
        return self._run_repo.list_runs(filters, limit=limit)

    def query_filtered(  # noqa: PLR0913
        self,
        *,
        category: Category | None = None,
        model_id: ModelId | None = None,
        profile: ProfileId | None = None,
        status: str | None = None,
        defect_code: str | None = None,
        seed: int | None = None,
        limit: int = 200,
    ) -> list[GenerationResult]:
        """Convenience filter query without requiring UI callers to construct RunFilter."""
        flt = RunFilter(
            category=category,
            model_id=model_id,
            profile=profile,
            status=status,
            defect_code=defect_code,
            seed=seed,
        )
        return self._run_repo.list_runs(flt, limit=limit)

    def get_run_detail(self, run_id: str) -> dict[str, object] | None:
        """Return request, result, telemetry, and audit history for a single run."""
        run = self._run_repo.get_run(run_id)
        if run is None:
            return None
        telemetry = self._telemetry_repo.list_for_run(run_id)
        audits = self._audit_repo.list_audits_for_run(run_id)
        return {
            "run": run,
            "telemetry": telemetry,
            "audits": audits,
        }

    def diff_runs(self, run_id_a: str, run_id_b: str) -> RunDiffResult:
        """Compute parameter differences, metric deltas, and SSIM between two runs."""
        run_a = self._run_repo.get_run(run_id_a)
        run_b = self._run_repo.get_run(run_id_b)
        if run_a is None or run_b is None:
            missing = run_id_a if run_a is None else run_id_b
            raise KeyError(f"Run not found: {missing}")

        req_a = run_a.request.model_dump(mode="json")
        req_b = run_b.request.model_dump(mode="json")
        changed_params: list[dict[str, object]] = []
        for field_name in req_a:
            if req_a[field_name] != req_b.get(field_name):
                changed_params.append(
                    {
                        "parameter": field_name,
                        "run_a": str(req_a[field_name]),
                        "run_b": str(req_b.get(field_name)),
                    }
                )

        tel_a = _primary_telemetry(self._telemetry_repo.list_for_run(run_id_a))
        tel_b = _primary_telemetry(self._telemetry_repo.list_for_run(run_id_b))

        metrics_a = self._collect_scalar_metrics(run_a, tel_a)
        metrics_b = self._collect_scalar_metrics(run_b, tel_b)
        all_keys = list(dict.fromkeys([*metrics_a.keys(), *metrics_b.keys()]))
        metric_deltas: list[dict[str, object]] = []
        for key in all_keys:
            val_a = metrics_a.get(key)
            val_b = metrics_b.get(key)
            delta = (val_b - val_a) if (val_a is not None and val_b is not None) else None
            metric_deltas.append(
                {
                    "metric": key,
                    "run_a": round(val_a, 4) if val_a is not None else None,
                    "run_b": round(val_b, 4) if val_b is not None else None,
                    "delta": round(delta, 4) if delta is not None else None,
                }
            )

        path_a = run_a.image_paths[0] if run_a.image_paths else None
        path_b = run_b.image_paths[0] if run_b.image_paths else None
        img_a = _load_rgb(path_a)
        img_b = _load_rgb(path_b)
        ssim_val: float | None = None
        if img_a is not None and img_b is not None:
            if img_b.size != img_a.size:
                img_b = img_b.resize(img_a.size, Image.Resampling.BILINEAR)
            ssim_val = compute_ssim(img_a, img_b)

        return RunDiffResult(
            run_id_a=run_id_a,
            run_id_b=run_id_b,
            image_a_path=path_a,
            image_b_path=path_b,
            ssim=ssim_val,
            changed_params=changed_params,
            metric_deltas=metric_deltas,
        )

    @staticmethod
    def _collect_scalar_metrics(
        run: GenerationResult,
        tel: TelemetrySnapshot | None,
    ) -> dict[str, float]:
        out: dict[str, float] = {}
        if tel is not None:
            out["latency_ms"] = float(tel.latency_ms)
            out["wall_ms"] = float(tel.wall_ms)
            out["torch_alloc_peak_mib"] = float(tel.torch_alloc_peak_mib)
            out["nvml_vram_delta_mib"] = float(tel.nvml_vram_delta_mib)
        for name, val in run.proxies.items():
            out[name] = float(val)
        return out

    def reproduce_run(self, run_id: str) -> ReproduceResult:
        """Re-execute a stored request under a fresh run_id and check determinism."""
        original = self._run_repo.get_run(run_id)
        if original is None:
            raise KeyError(f"Run not found: {run_id}")

        fresh_request = original.request.model_copy(
            update={"request_id": f"repro_{uuid.uuid4().hex[:12]}"}
        )
        reproduced = self._synthesis.generate(fresh_request)
        orig_path = original.image_paths[0] if original.image_paths else None
        new_path = reproduced.image_paths[0] if reproduced.image_paths else None

        orig_img = _load_rgb(orig_path)
        new_img = _load_rgb(new_path)
        orig_sha = hashlib.sha256(orig_img.tobytes()).hexdigest() if orig_img is not None else None
        new_sha = hashlib.sha256(new_img.tobytes()).hexdigest() if new_img is not None else None
        exact_match = bool(orig_sha and new_sha and orig_sha == new_sha)

        ssim_val: float | None = None
        if orig_img is not None and new_img is not None:
            if new_img.size != orig_img.size:
                new_img = new_img.resize(orig_img.size, Image.Resampling.BILINEAR)
            ssim_val = compute_ssim(orig_img, new_img)

        passes = exact_match or (ssim_val is not None and ssim_val >= self._ssim_repro_min)
        ssim_text = f"{ssim_val:.6f}" if ssim_val is not None else "n/a"
        match_label = "BIT-IDENTICAL" if exact_match else f"SSIM={ssim_text}"
        status_label = "PASS" if passes else "DIVERGED"
        summary = (
            f"Reproduced {run_id} -> {reproduced.run_id}: {status_label} ({match_label}, "
            f"threshold >= {self._ssim_repro_min:.3f})."
        )
        return ReproduceResult(
            original_run_id=run_id,
            new_run_id=reproduced.run_id,
            original_image_path=orig_path,
            new_image_path=new_path,
            original_sha256=orig_sha,
            new_sha256=new_sha,
            exact_match=exact_match,
            ssim=ssim_val,
            passes_repro_tolerance=passes,
            summary=summary,
        )
