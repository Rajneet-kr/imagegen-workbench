"""Unit tests for ModelManager state machine, swaps, budget check, and leak detection."""

from __future__ import annotations

import pytest

from imagegen.contracts import ManagerState, ModelId, ProfileId
from imagegen.manager import InsufficientVramError, ManagerBackends, ModelManager
from tests.fixtures import FakeCuda, FakeEngine, FakeNvml


def _make_manager(
    *,
    cuda: FakeCuda,
    nvml: FakeNvml,
    offload_models: set[ModelId] | None = None,
    leak_tolerance_mib: float = 150.0,
) -> tuple[ModelManager, dict[tuple[ModelId, ProfileId], FakeEngine]]:
    created: dict[tuple[ModelId, ProfileId], FakeEngine] = {}
    offload = offload_models or set()

    def _factory(mid: ModelId):
        def _load(profile: ProfileId) -> FakeEngine:
            eng = FakeEngine(
                mid,
                profile,
                cuda=cuda,
                alloc_bytes=200 * 1024 * 1024,
                offload_active=(mid in offload or profile == ProfileId.P3),
            )
            created[(mid, profile)] = eng
            return eng

        return _load

    loaders = {mid: _factory(mid) for mid in ModelId}
    estimates = {
        (ModelId.SD15, ProfileId.P2): 3400.0,
        (ModelId.SDXL_TURBO, ProfileId.P3): 6400.0,
        (ModelId.BIGGAN_DEEP_256, ProfileId.P1): 700.0,
    }
    mgr = ModelManager(
        loaders=loaders,
        vram_estimates=estimates,
        safety_margin_mib=512.0,
        leak_tolerance_mib=leak_tolerance_mib,
        backends=ManagerBackends(nvml=nvml, cuda_cleanup=cuda, cuda_memory=cuda),
    )
    return mgr, created


def test_lease_swap_evict_and_status_transitions() -> None:
    cuda = FakeCuda()
    nvml = FakeNvml(free_mib=7500.0)
    mgr, created = _make_manager(cuda=cuda, nvml=nvml)

    assert mgr.status().state == ManagerState.UNLOADED

    with mgr.lease(ModelId.SD15, ProfileId.P2) as eng:
        assert mgr.status().state == ManagerState.BUSY
        assert mgr.status().model_id == ModelId.SD15
        assert eng.model_id == ModelId.SD15

    assert mgr.status().state == ManagerState.READY

    # Swapping to BigGAN must evict SD15 first
    with mgr.lease(ModelId.BIGGAN_DEEP_256, ProfileId.P1) as eng2:
        assert eng2.model_id == ModelId.BIGGAN_DEEP_256
        sd15_eng = created[(ModelId.SD15, ProfileId.P2)]
        assert sd15_eng.unloaded is True
        assert "to:cpu" in sd15_eng.module.calls

    snap = mgr.evict()
    assert snap is not None
    assert snap.stage == "evict"
    assert mgr.status().state == ManagerState.UNLOADED
    assert mgr.status().torch_alloc_mib == 0.0


def test_offload_eviction_calls_hooks_instead_of_to_cpu() -> None:
    cuda = FakeCuda()
    nvml = FakeNvml(free_mib=7500.0)
    mgr, created = _make_manager(cuda=cuda, nvml=nvml, offload_models={ModelId.SDXL_TURBO})

    with mgr.lease(ModelId.SDXL_TURBO, ProfileId.P3):
        pass
    mgr.evict()

    sdxl_eng = created[(ModelId.SDXL_TURBO, ProfileId.P3)]
    assert "maybe_free_model_hooks" in sdxl_eng.module.calls
    assert "to:cpu" not in sdxl_eng.module.calls


def test_budget_check_refuses_oversized_load() -> None:
    cuda = FakeCuda()
    nvml = FakeNvml(free_mib=3000.0)  # available = 3000 - 512 = 2488 < 6400
    mgr, _ = _make_manager(cuda=cuda, nvml=nvml)

    with pytest.raises(InsufficientVramError), mgr.lease(ModelId.SDXL_TURBO, ProfileId.P3):
        pass
    assert mgr.status().state == ManagerState.UNLOADED


def test_eviction_detects_vram_leak_and_sets_error() -> None:
    # 200 MiB survives cleanup > 150 MiB tolerance
    cuda = FakeCuda(leak_bytes=200 * 1024 * 1024)
    nvml = FakeNvml(free_mib=7500.0)
    mgr, _ = _make_manager(cuda=cuda, nvml=nvml, leak_tolerance_mib=150.0)

    with mgr.lease(ModelId.SD15, ProfileId.P2):
        pass

    mgr.evict()
    st = mgr.status()
    assert st.state == ManagerState.ERROR
    assert st.error is not None and "leak_suspected" in st.error


def test_cancel_flag_lifecycle() -> None:
    cuda = FakeCuda()
    nvml = FakeNvml(free_mib=7500.0)
    mgr, _ = _make_manager(cuda=cuda, nvml=nvml)

    with mgr.lease(ModelId.SD15, ProfileId.P2):
        assert mgr.is_cancelled() is False
        mgr.cancel_active()
        assert mgr.is_cancelled() is True

    # New lease resets cancel flag
    with mgr.lease(ModelId.SD15, ProfileId.P2):
        assert mgr.is_cancelled() is False
