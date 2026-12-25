"""SynthesisService orchestrating ModelManager, precision, OOM ladder, telemetry, and storage."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import torch

from imagegen.contracts import GenerationRequest, GenerationResult, ModelId, ProfileId
from imagegen.logging_setup import bind_run_id, clear_run_id, get_logger
from imagegen.manager import (
    CancelledByManager,
    InsufficientVramError,
    ModelManager,
    OomContext,
    OomLadderConfig,
    build_pipeline_oom_callbacks,
    run_with_oom_ladder,
)
from imagegen.optimization import precision_scope
from imagegen.storage import JsonlMirror, RunRepo, SavedImage, TelemetryRepo, save_run_images
from imagegen.telemetry import TelemetryCollector


class SynthesisService:
    """Executes single-request generation and persists images, runs, and telemetry."""

    def __init__(
        self,
        manager: ModelManager,
        run_repo: RunRepo,
        telemetry_repo: TelemetryRepo,
        jsonl_mirror: JsonlMirror,
        artifacts_dir: Path,
    ) -> None:
        self._manager = manager
        self._run_repo = run_repo
        self._telemetry_repo = telemetry_repo
        self._jsonl = jsonl_mirror
        self._artifacts_dir = Path(artifacts_dir)
        self._log = get_logger(__name__)

    def _effective_profile(self, req: GenerationRequest) -> ProfileId:
        if req.model_id == ModelId.SDXL_TURBO and req.profile == ProfileId.P2:
            return ProfileId.P3
        return req.profile

    def generate(self, req: GenerationRequest) -> GenerationResult:
        """Run end-to-end generation, telemetry capture, artifact saving, and DB persistence."""
        bind_run_id(req.request_id)
        profile = self._effective_profile(req)
        effective_req = (
            req if profile == req.profile else req.model_copy(update={"profile": profile})
        )

        try:
            result = self._execute_locked(effective_req, profile)
        finally:
            clear_run_id()
        return result

    def _execute_locked(self, req: GenerationRequest, profile: ProfileId) -> GenerationResult:
        saved_images: list[SavedImage] = []
        try:
            with self._manager.lease(req.model_id, profile) as engine:
                pipe_obj = next(iter(engine.torch_modules()), None)
                callbacks = build_pipeline_oom_callbacks(pipe_obj) if pipe_obj is not None else None
                est_mib = self._manager.estimate_vram_mib(req.model_id, profile)

                def _attempt(attempt_req: GenerationRequest, _ctx: OomContext) -> GenerationResult:
                    with (
                        precision_scope(profile),
                        TelemetryCollector(stage="generate", num_steps=attempt_req.steps) as tc,
                    ):
                        res = engine.generate(attempt_req, cancel_check=self._manager.is_cancelled)
                    return res.model_copy(update={"telemetry": tc.snapshot})

                ladder_cfg = OomLadderConfig(
                    callbacks=callbacks,
                    estimated_mib=est_mib,
                )
                result = run_with_oom_ladder(req, _attempt, config=ladder_cfg)

                pop_fn = getattr(engine, "pop_images", None)
                pil_images = pop_fn() if callable(pop_fn) else []
                if pil_images:
                    saved_images = save_run_images(
                        pil_images,
                        result.request,
                        self._artifacts_dir,
                        result.run_id,
                        created_at=result.created_at,
                    )
                    result = result.model_copy(
                        update={"image_paths": [str(s.path) for s in saved_images]}
                    )

        except InsufficientVramError as exc:
            result = self._failure_result(req, status="unsupported", error=str(exc))
        except CancelledByManager as exc:
            result = self._failure_result(req, status="error", error=str(exc))
        except Exception as exc:
            self._log.error("synthesis_failed", error=f"{type(exc).__name__}: {exc}")
            result = self._failure_result(req, status="error", error=f"{type(exc).__name__}: {exc}")

        self._persist(result, saved_images)
        return result

    def _failure_result(
        self,
        req: GenerationRequest,
        *,
        status: str,
        error: str,
    ) -> GenerationResult:
        return GenerationResult(
            run_id=req.request_id,
            request=req,
            status=status,  # type: ignore[arg-type]
            degradations=[],
            applied_profile=None,
            effective_width=req.width,
            effective_height=req.height,
            effective_steps=req.steps,
            image_paths=[],
            telemetry=None,
            proxies={},
            error=error,
            created_at=datetime.now(UTC),
            prompt_hash=req.prompt_hash(),
            library_versions={"torch": torch.__version__},
        )

    def _persist(self, result: GenerationResult, saved_images: list[SavedImage]) -> None:
        self._run_repo.save_run(result, saved_images=saved_images)
        if result.telemetry is not None:
            self._telemetry_repo.save_snapshot(result.run_id, result.telemetry)
        self._jsonl.append_run(result)
