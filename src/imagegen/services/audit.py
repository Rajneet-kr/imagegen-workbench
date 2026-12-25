"""Defect audit service: proxy evaluation, SQLite audit saving, and limitation drafts."""

from __future__ import annotations

import re
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw

from imagegen.contracts import Category, DefectAuditRecord, ModelId
from imagegen.metrics import ClipScorer, compute_image_proxies, evaluate_proxies
from imagegen.storage import AuditRepo, RunRepo

ProxyFlag = Literal["pass", "warn", "fail"]
MAX_TOP_CODES = 3
HIGH_SEVERITY_MIN = 2
BORDER_WIDTH_PX = 6
MIN_ATTR_PAIR_LEN = 2


@dataclass
class ProxyInspectionResult:
    """Result of evaluating an image against proxy thresholds."""

    run_id: str | None
    image_path: str
    category: Category
    model_id: ModelId
    proxies: dict[str, float]
    proxy_flags: dict[str, ProxyFlag]
    suggested_codes: list[str]
    annotated_image: Image.Image


def _annotate_image(img: Image.Image, flags: dict[str, ProxyFlag]) -> Image.Image:
    annotated = img.convert("RGB").copy()
    has_fail = any(v == "fail" for v in flags.values())
    has_warn = any(v == "warn" for v in flags.values())
    color = (220, 38, 38) if has_fail else ((234, 179, 8) if has_warn else (22, 163, 74))
    draw = ImageDraw.Draw(annotated)
    w, h = annotated.size
    for offset in range(min(BORDER_WIDTH_PX, max(1, min(w, h) // 16))):
        draw.rectangle([offset, offset, w - 1 - offset, h - 1 - offset], outline=color)
    return annotated


def _extract_targets(prompt: str, cat_spec: dict[str, Any]) -> tuple[list[str], list[str]]:
    target_texts: list[str] = []
    sub_prompts: list[str] = []
    for entry in cat_spec.get("prompts", []):
        if isinstance(entry, dict) and entry.get("text") == prompt:
            if isinstance(entry.get("target_text"), list):
                target_texts = [str(t) for t in entry["target_text"] if str(t).strip()]
            if isinstance(entry.get("attributes"), list):
                sub_prompts = [
                    f"a {pair[0]} {pair[1]}"
                    for pair in entry["attributes"]
                    if isinstance(pair, (list, tuple)) and len(pair) >= MIN_ATTR_PAIR_LEN
                ]
            break
    if not target_texts:
        quoted = re.findall(r'"([^"]+)"', prompt)
        target_texts = [q.strip() for q in quoted if q.strip()]
    return target_texts, sub_prompts


class AuditService:
    """Computes diagnostic proxies, saves confirmed defect audits, and drafts limitations."""

    def __init__(  # noqa: PLR0913
        self,
        *,
        run_repo: RunRepo,
        audit_repo: AuditRepo,
        thresholds: dict[str, Any],
        taxonomy: dict[str, Any],
        categories: dict[Category, dict[str, Any]],
        clip_scorer: ClipScorer | None = None,
        ocr_engine: Any = None,
    ) -> None:
        self._run_repo = run_repo
        self._audit_repo = audit_repo
        self._thresholds = thresholds
        self._taxonomy = taxonomy
        self._categories = categories
        self._clip_scorer = clip_scorer
        self._ocr_engine = ocr_engine

    def taxonomy_categories(self) -> dict[str, dict[str, Any]]:
        """Return raw defect taxonomy category mapping."""
        cats = self._taxonomy.get("categories", {})
        return dict(cats) if isinstance(cats, dict) else {}

    def all_defect_codes(self) -> list[str]:
        """Return ordered list of all defined taxonomy defect codes."""
        codes: list[str] = []
        for spec in self.taxonomy_categories().values():
            raw_codes = spec.get("codes", {}) if isinstance(spec, dict) else {}
            codes.extend(str(k) for k in raw_codes)
        return codes

    def list_auditable_runs(self, *, limit: int = 100) -> list[dict[str, str]]:
        """Return compact run summaries for Tab 5 dropdown selection."""
        runs = self._run_repo.list_runs(limit=limit)
        items: list[dict[str, str]] = []
        for run in runs:
            req = run.request
            items.append(
                {
                    "run_id": run.run_id,
                    "label": (
                        f"{run.run_id} | {req.model_id.value} | {req.category.value} "
                        f"| seed={req.seed}"
                    ),
                    "image_path": run.image_paths[0] if run.image_paths else "",
                    "category": req.category.value,
                    "model_id": req.model_id.value,
                    "prompt": req.prompt,
                }
            )
        return items

    def run_proxy_metrics(  # noqa: PLR0913
        self,
        *,
        run_id: str | None = None,
        image_path: str | Path | None = None,
        image: Image.Image | None = None,
        category: Category | None = None,
        model_id: ModelId | None = None,
        prompt: str = "",
        target_texts: list[str] | None = None,
        sub_prompts: list[str] | None = None,
    ) -> ProxyInspectionResult:
        """Compute proxies, pass/warn/fail flags, and unconfirmed suggested codes."""
        resolved_cat = category or Category.PORTRAIT
        resolved_model = model_id or ModelId.SD15
        resolved_prompt = prompt
        resolved_path = str(image_path) if image_path is not None else ""

        if run_id:
            run = self._run_repo.get_run(run_id)
            if run is not None:
                resolved_cat = category or run.request.category
                resolved_model = model_id or run.request.model_id
                if not resolved_prompt:
                    resolved_prompt = run.request.prompt
                if not resolved_path and run.image_paths:
                    resolved_path = run.image_paths[0]

        img_obj = image
        if img_obj is None:
            if not resolved_path:
                raise ValueError("Provide an image, image_path, or run_id with a saved image.")
            path_obj = Path(resolved_path)
            if not path_obj.is_file():
                raise FileNotFoundError(f"Image file not found: {path_obj}")
            with Image.open(path_obj) as loaded:
                img_obj = loaded.convert("RGB")

        cat_spec = self._categories.get(resolved_cat, {})
        inferred_targets, inferred_subs = _extract_targets(resolved_prompt, cat_spec)
        use_targets = target_texts if target_texts is not None else inferred_targets
        use_subs = sub_prompts if sub_prompts is not None else inferred_subs

        proxies = compute_image_proxies(
            img_obj,
            category=resolved_cat,
            prompt=resolved_prompt,
            target_texts=use_targets,
            sub_prompts=use_subs,
            clip_scorer=self._clip_scorer,
            ocr_engine=self._ocr_engine,
        )
        flags, suggested = evaluate_proxies(
            proxies,
            category=resolved_cat,
            thresholds=self._thresholds,
        )

        if run_id:
            images = self._run_repo.list_images(run_id)
            image_id = str(images[0]["image_id"]) if images else resolved_path
            self._audit_repo.save_proxies(run_id, image_id, proxies)

        return ProxyInspectionResult(
            run_id=run_id,
            image_path=resolved_path,
            category=resolved_cat,
            model_id=resolved_model,
            proxies=proxies,
            proxy_flags=flags,
            suggested_codes=suggested,
            annotated_image=_annotate_image(img_obj, flags),
        )

    def save_audit(  # noqa: PLR0913
        self,
        *,
        run_id: str | None = None,
        image_path: str = "",
        category: Category = Category.PORTRAIT,
        model_id: ModelId = ModelId.SD15,
        defect_codes: list[str] | None = None,
        severity: Literal[0, 1, 2, 3] = 0,
        notes: str = "",
        suggested_codes: list[str] | None = None,
        proxies: dict[str, float] | None = None,
        proxy_flags: dict[str, ProxyFlag] | None = None,
        auditor: str = "manual",
    ) -> DefectAuditRecord:
        """Persist a manually confirmed DefectAuditRecord into SQLite."""
        audit_id = f"aud_{uuid.uuid4().hex[:12]}"
        record = DefectAuditRecord(
            audit_id=audit_id,
            run_id=run_id,
            image_path=image_path,
            category=category,
            model_id=model_id,
            defect_codes=list(dict.fromkeys(defect_codes or [])),
            severity=severity,
            suggested_codes=list(dict.fromkeys(suggested_codes or [])),
            proxies=proxies or {},
            proxy_flags=proxy_flags or {},
            notes=notes,
            auditor=auditor,
            created_at=datetime.now(UTC),
        )
        image_id = image_path or None
        if run_id:
            images = self._run_repo.list_images(run_id)
            if images:
                image_id = str(images[0]["image_id"])
        self._audit_repo.save_audit(record, image_id=image_id)
        return record

    def defect_counts_by_category(
        self,
        *,
        model_id: ModelId | None = None,
        category: Category | None = None,
        confirmed_only: bool = True,
    ) -> list[dict[str, object]]:
        """Aggregate defect tag counts by category and code for visualization/templates."""
        rows = self._audit_repo.list_audits(category=category, model_id=model_id)
        counts: Counter[tuple[str, str]] = Counter()
        for row in rows:
            audit_id = str(row["audit_id"])
            cat = str(row["category"])
            for code, confirmed in self._audit_repo.list_tags_for_audit(audit_id):
                if confirmed_only and not confirmed:
                    continue
                counts[(cat, code)] += 1

        records = [
            {"category": cat, "defect_code": code, "count": count}
            for (cat, code), count in sorted(counts.items(), key=lambda x: (-x[1], x[0]))
        ]
        return records

    def list_audits_with_tags(
        self,
        *,
        category: Category | None = None,
        model_id: ModelId | None = None,
        defect_code: str | None = None,
    ) -> list[dict[str, object]]:
        """Return stored audit rows enriched with confirmed and suggested tag lists."""
        rows = self._audit_repo.list_audits(
            category=category,
            model_id=model_id,
            defect_code=defect_code,
        )
        enriched: list[dict[str, object]] = []
        for row in rows:
            item = dict(row)
            tags = self._audit_repo.list_tags_for_audit(str(item["audit_id"]))
            item["confirmed_codes"] = [c for c, ok in tags if ok]
            item["suggested_codes"] = [c for c, ok in tags if not ok]
            enriched.append(item)
        return enriched

    def generate_limitations_paragraph(
        self,
        *,
        model_id: ModelId | None = None,
        category: Category | None = None,
    ) -> str:
        """Generate a deterministic, template-based limitations paragraph from audit stats."""
        audits = self.list_audits_with_tags(category=category, model_id=model_id)
        scope_parts: list[str] = []
        if model_id is not None:
            scope_parts.append(f"model `{model_id.value}`")
        if category is not None:
            scope_parts.append(f"category `{category.value}`")
        scope_desc = (
            " and ".join(scope_parts) if scope_parts else "all audited models and categories"
        )

        if not audits:
            return (
                f"Across {scope_desc}, 0 defect audits have been recorded so far; "
                "run proxy diagnostics and save confirmed audit tags in Tab 5 to quantify "
                "failure rates."
            )

        total = len(audits)
        sev_high = sum(1 for a in audits if int(str(a.get("severity", 0))) >= HIGH_SEVERITY_MIN)
        defect_audits = sum(1 for a in audits if a.get("confirmed_codes"))
        code_counter: Counter[str] = Counter()
        cat_counter: Counter[str] = Counter()
        for audit in audits:
            codes = audit.get("confirmed_codes", [])
            if isinstance(codes, list) and codes:
                cat_counter[str(audit.get("category", "unknown"))] += 1
                for code in codes:
                    code_counter[str(code)] += 1

        rate_pct = (100.0 * defect_audits) / total
        high_pct = (100.0 * sev_high) / total
        if not code_counter:
            return (
                f"Across {total} audited sample(s) for {scope_desc}, 0 confirmed defect tags "
                f"were recorded ({sev_high} sample(s) with severity >= 2)."
            )

        top_codes = ", ".join(
            f"`{code}` ({cnt}/{total}, {(100.0 * cnt) / total:.1f}%)"
            for code, cnt in code_counter.most_common(MAX_TOP_CODES)
        )
        top_cats = ", ".join(
            f"`{cat}` ({cnt})" for cat, cnt in cat_counter.most_common(MAX_TOP_CODES)
        )
        return (
            f"Across {total} audited sample(s) for {scope_desc}, confirmed defects occurred in "
            f"{defect_audits}/{total} sample(s) ({rate_pct:.1f}%), with {sev_high} sample(s) "
            f"({high_pct:.1f}%) rated moderate-to-severe (severity >= 2). The most frequent "
            f"confirmed failure modes were {top_codes}, concentrated primarily in {top_cats}."
        )
