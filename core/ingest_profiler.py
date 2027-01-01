#!/usr/bin/env python3
"""
ingest_profiler.py — per-step ingestion timing, built into the pipeline.

The profiler wraps (monkey-patches at import time) the real step functions with
a transparent timer:

    wrapper = timer(original)   ->  calls original(*a, **kw), returns its result
                                    UNCHANGED, and records (step, duration)

No step function is rewritten: patch() is called once at server startup and
every wrapper is a pass-through. Set RAGY_PROFILE_INGEST=0 to disable.

Written per ingestion (see api.main._run_ingest_sync):

    ingestion_stats/<video_id>.json   detailed record for this run
    ingestion_stats/_all.json         cumulative list of every run

Concurrency
-----------
api.main runs ingestion on a ThreadPoolExecutor(max_workers=2), so two videos
can be in flight at once. Timings are therefore recorded into a per-run
registry bound to the running thread — never a process-wide accumulator, which
would silently blend two videos into one set of numbers.
"""

from __future__ import annotations

import functools
import importlib
import json
import logging
import os
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATS_DIR = BASE_DIR / "ingestion_stats"
ALL_FILE = "_all.json"

VALID_TYPES = ("lecture", "podcast", "court")
VALID_LANGS = ("ar", "fr", "en")

# The 8 steps the report always contains (0.0 when the step did not run).
CANONICAL_STEPS: Tuple[str, ...] = (
    "transcription",
    "diarization",
    "frame_extraction",
    "ocr",
    "captions",
    "embeddings",
    "graph",
    "indexing",
)

# Extra real steps of THIS pipeline, also reported inside "steps" because they
# cost real wall-clock time and would otherwise be invisible in the totals.
EXTRA_STEPS: Tuple[str, ...] = (
    "chunking",
    "clip_embeddings",
    "video_description",
    "graph_enrich",
    "metadata",
)


def enabled() -> bool:
    return os.getenv("RAGY_PROFILE_INGEST", "1").strip().lower() not in (
        "0", "false", "no", "off",
    )


# =====================================================================
#  Per-run timing registry
# =====================================================================

_LOCK = threading.RLock()
_TL = threading.local()
_ACTIVE: List["Run"] = []          # runs currently being timed

_COMPONENT_INIT_S: float = 0.0     # model-loading time, measured once at startup
_PATCH_REPORT: Dict[str, List[str]] = {"wrapped": [], "not_found": []}


class Run:
    """Everything recorded for a single ingestion."""

    def __init__(self, video_id: str) -> None:
        self.video_id = video_id
        self.totals: Dict[str, float] = {}          # step -> summed seconds
        self.calls: Dict[str, int] = {}             # step -> number of calls
        self.nested: Dict[str, Dict[str, float]] = {}   # parent -> {child: s}
        self.counters: Dict[str, Any] = {}          # harvested from returns
        self.stack: List[str] = []                  # call stack, this thread

    def record(self, step: str, duration: float, parent: Optional[str]) -> None:
        self.totals[step] = self.totals.get(step, 0.0) + duration
        self.calls[step] = self.calls.get(step, 0) + 1
        if parent:
            self.nested.setdefault(parent, {})
            self.nested[parent][step] = self.nested[parent].get(step, 0.0) + duration


def _current_run() -> Optional[Run]:
    """
    The run this call belongs to.

    Normally the thread-local set by start_run(). If a patched function is
    reached from a thread that has none (a worker spawned inside a step), fall
    back to the single active run — but only when exactly one is active, so
    concurrent ingestions drop the sample instead of cross-contaminating.
    """
    run = getattr(_TL, "run", None)
    if run is not None:
        return run
    with _LOCK:
        return _ACTIVE[0] if len(_ACTIVE) == 1 else None


def start_run(video_id: str) -> Run:
    run = Run(video_id)
    _TL.run = run
    with _LOCK:
        _ACTIVE.append(run)
    return run


def end_run(run: Run) -> None:
    if getattr(_TL, "run", None) is run:
        _TL.run = None
    with _LOCK:
        try:
            _ACTIVE.remove(run)
        except ValueError:
            pass


def set_component_init_seconds(seconds: float) -> None:
    """Record how long model loading took, so it can be reported per run."""
    global _COMPONENT_INIT_S
    _COMPONENT_INIT_S = round(float(seconds), 2)


# =====================================================================
#  Monkey-patching
# =====================================================================

_PATCHED: List[Tuple[Any, str, Callable]] = []   # (owner, attr, original)


def _timed(original: Callable, step: str, collector: Optional[Callable] = None) -> Callable:
    """Return a transparent timing wrapper around `original`."""

    @functools.wraps(original)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        run = _current_run()
        if run is None:                    # not profiling — zero overhead path
            return original(*args, **kwargs)

        parent = run.stack[-1] if run.stack else None
        run.stack.append(step)
        t0 = time.perf_counter()
        try:
            result = original(*args, **kwargs)
        finally:
            # recorded even when the step raises — a failed step still burns time
            dt = time.perf_counter() - t0
            run.stack.pop()
            run.record(step, dt, parent)
        if collector is not None:
            try:
                collector(run, result, args, kwargs)
            except Exception:      # never let bookkeeping break the pipeline
                pass
        return result

    wrapper.__ragy_profiled__ = True          # type: ignore[attr-defined]
    wrapper.__ragy_original__ = original      # type: ignore[attr-defined]
    wrapper.__ragy_step__ = step              # type: ignore[attr-defined]
    return wrapper


# ── collectors: harvest counts/metadata from the values the pipeline
#    already returns. They never modify the returned object. ──────────

def _c_transcription(run: Run, result: Any, args: Any, kwargs: Any) -> None:
    segs = getattr(result, "segments", None)
    if segs is not None:
        run.counters["n_segments"] = len(segs)
    dur = getattr(result, "duration_seconds", None)
    if dur:
        run.counters["duration_from_transcript"] = float(dur)
    run.counters["has_diarization"] = bool(getattr(result, "has_diarization", False))
    lang = getattr(result, "language", None)
    if lang:
        run.counters["detected_language"] = str(lang)


def _c_chunking(run: Run, result: Any, args: Any, kwargs: Any) -> None:
    chunks = getattr(result, "chunks", None)
    if chunks is None and isinstance(result, list):
        chunks = result
    if chunks is not None:
        run.counters["n_speech_chunks"] = len(chunks)


def _c_frames(run: Run, result: Any, args: Any, kwargs: Any) -> None:
    frames, ts_index = None, None
    if isinstance(result, tuple) and len(result) == 2:
        frames, ts_index = result
    elif isinstance(result, list):
        frames = result
    if frames is not None:
        run.counters["n_frames"] = len(frames)
    if ts_index is not None:
        dur = getattr(ts_index, "duration_s", None)
        if dur:
            run.counters["duration_from_video"] = float(dur)
        fps = getattr(ts_index, "fps", None)
        if fps:
            run.counters["fps"] = float(fps)
        tf = getattr(ts_index, "total_frames", None)
        if tf:
            run.counters["total_video_frames"] = int(tf)


def _c_vision(run: Run, result: Any, args: Any, kwargs: Any) -> None:
    if isinstance(result, list):
        run.counters["n_visual_chunks"] = len(result)


def _c_embeddings(run: Run, result: Any, args: Any, kwargs: Any) -> None:
    if isinstance(result, list):
        run.counters["n_embedded_chunks"] = len(result)


def _c_indexing(run: Run, result: Any, args: Any, kwargs: Any) -> None:
    # args[0] is `self` (we patch the unbound function on the class)
    chunks = kwargs.get("chunks")
    if chunks is None and len(args) > 1:
        chunks = args[1]
    if chunks is not None:
        try:
            run.counters["n_chunks_indexed"] = (
                run.counters.get("n_chunks_indexed", 0) + len(chunks)
            )
        except TypeError:
            pass


def _c_graph(run: Run, result: Any, args: Any, kwargs: Any) -> None:
    for src, dst in (("n_nodes", "graph_nodes"),
                     ("n_edges", "graph_edges"),
                     ("n_communities", "graph_communities")):
        val = getattr(result, src, None)
        if val is not None:
            run.counters[dst] = int(val)


# ── patch table: (module, class, attribute, step name, collector) ────
#   `class = None` means the attribute lives on the module itself.

_PATCH_TABLE: List[Tuple[str, Optional[str], str, str, Optional[Callable]]] = [
    # 1. audio / transcription
    ("core.transcription", "VideoTranscriber", "process_video", "transcription", _c_transcription),
    ("core.transcription", "VideoTranscriber", "_extract_audio", "audio_extraction", None),
    ("core.transcription", "VideoTranscriber", "_transcribe_smart", "asr_whisper", None),
    ("core.transcription", "VideoTranscriber", "_align", "alignment", None),
    ("core.transcription", "VideoTranscriber", "_run_diarization", "diarization", None),
    # 2. chunking
    ("core.chunking", "SemanticChunker", "chunk", "chunking", _c_chunking),
    # 3. vision
    ("core.vision_indexer", "VisionIndexer", "index_video", "vision_total", _c_vision),
    ("core.vision_indexer", "VisionIndexer", "_synthesize_video_description", "video_description", None),
    ("core.keyframe_extractor", "KeyframeExtractor", "extract", "frame_extraction", _c_frames),
    ("core.vlm_client", "VLMClient", "describe_keyframe", "captions", None),
    ("core.ocr", "UnifiedOCREngine", "extract_text", "ocr", None),
    ("core.clip_embedder", "CLIPEmbedder", "embed_images", "clip_embeddings", None),
    # 4. embeddings
    ("core.embeddings", "EmbeddingGenerator", "generate_chunks", "embeddings", _c_embeddings),
    # 5. storage / FAISS indexing
    ("core.storage", "VideoStore", "add_embedded_chunks", "indexing", _c_indexing),
    # 6. knowledge graph
    ("core.graph_builder", "GraphBuilder", "build_video_graph", "graph", _c_graph),
    ("core.graph_extractor", "GraphExtractor", "extract_from_chunks", "graph_extraction", None),
    ("core.graph_store", "GraphStore", "detect_communities", "graph_communities_leiden", None),
    ("core.graph_store", "GraphStore", "save", "graph_save", None),
    ("core.graph_store", "GraphStore", "enrich_from_video_store", "graph_enrich", None),
    # 7. video metadata
    ("core.metadata", "VideoMetadataRegistry", "generate_and_register", "metadata", None),
]

# Children that are themselves reported as top-level steps: their time is
# subtracted from the parent so the numbers in "steps" never double-count.
_SUBTRACT_FROM_PARENT: Dict[str, Tuple[str, ...]] = {
    "transcription": ("diarization",),
    "captions": ("ocr",),
}


def patch(verbose: bool = True) -> Dict[str, List[str]]:
    """
    Wrap every step function found. Idempotent — safe to call again.

    Returns {"wrapped": [...], "not_found": [...]}.
    """
    global _PATCH_REPORT
    wrapped: List[str] = []
    not_found: List[str] = []

    for mod_name, cls_name, attr, step, collector in _PATCH_TABLE:
        label = f"{mod_name}.{cls_name + '.' if cls_name else ''}{attr}"
        try:
            mod = importlib.import_module(mod_name)
        except Exception as e:
            not_found.append(f"{label}  (import failed: {e})")
            continue

        owner = mod if cls_name is None else getattr(mod, cls_name, None)
        if owner is None:
            not_found.append(f"{label}  (class missing)")
            continue

        original = getattr(owner, attr, None)
        if original is None or not callable(original):
            not_found.append(f"{label}  (attribute missing)")
            continue
        if getattr(original, "__ragy_profiled__", False):
            wrapped.append(f"{label} → {step}")
            continue

        setattr(owner, attr, _timed(original, step, collector))
        _PATCHED.append((owner, attr, original))
        wrapped.append(f"{label} → {step}")

    _PATCH_REPORT = {"wrapped": wrapped, "not_found": not_found}
    if verbose:
        logger.info("profiler: wrapped %d step function(s)", len(wrapped))
        for n in not_found:
            logger.warning("profiler: NOT wrapped — %s", n)
    return _PATCH_REPORT


def unpatch() -> None:
    """Restore every original function (reverse order)."""
    while _PATCHED:
        owner, attr, original = _PATCHED.pop()
        try:
            setattr(owner, attr, original)
        except Exception:
            pass


# =====================================================================
#  Record building / writing
# =====================================================================

def _probe_duration(video_path: Path) -> Optional[float]:
    """Real video duration in seconds — cv2 first, ffprobe as fallback."""
    try:
        import cv2  # already a pipeline dependency
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            cap.release()
            if fps > 0 and n > 0:
                return round(float(n) / float(fps), 2)
    except Exception:
        pass
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            capture_output=True, text=True, timeout=60,
        )
        if out.returncode == 0 and out.stdout.strip():
            return round(float(out.stdout.strip()), 2)
    except Exception:
        pass
    return None


def _build_steps(run: Run) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Turn the raw registry into the reported `steps` + `steps_detail`."""
    totals, calls, nested = run.totals, run.calls, run.nested

    steps: Dict[str, float] = {}
    for name in CANONICAL_STEPS + EXTRA_STEPS:
        value = totals.get(name, 0.0)
        for child in _SUBTRACT_FROM_PARENT.get(name, ()):
            value -= nested.get(name, {}).get(child, 0.0)
        steps[name] = round(max(value, 0.0), 3)

    detail = {
        "raw_totals_s": {k: round(v, 3) for k, v in sorted(totals.items())},
        "calls": dict(sorted(calls.items())),
        "nested_s": {
            p: {c: round(v, 3) for c, v in sorted(ch.items())}
            for p, ch in sorted(nested.items())
        },
        "note": (
            "steps['transcription'] excludes diarization (nested inside "
            "process_video); steps['captions'] excludes the OCR performed inside "
            "describe_keyframe. steps['graph'] is the FULL graph build "
            "(entity/relation extraction + Leiden communities + save) — the "
            "breakdown is in raw_totals_s."
        ),
    }
    return steps, detail


_WRITE_LOCK = threading.Lock()


def _append_all(record: Dict[str, Any], stats_dir: Path) -> None:
    """
    Append this run to the cumulative _all.json (read-modify-write).

    Serialised: two ingest workers finishing together would otherwise each read
    the same list and the second write would drop the first run.
    """
    all_path = stats_dir / ALL_FILE
    with _WRITE_LOCK:
        runs: List[Dict[str, Any]] = []
        if all_path.exists():
            try:
                loaded = json.loads(all_path.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    runs = loaded
                elif isinstance(loaded, dict) and isinstance(loaded.get("runs"), list):
                    runs = loaded["runs"]
            except Exception as e:
                backup = all_path.with_suffix(".corrupt.json")
                shutil.copy2(all_path, backup)
                logger.warning(
                    "profiler: %s unreadable (%s); backed up to %s, starting fresh",
                    all_path.name, e, backup.name,
                )
                runs = []
        runs.append(record)
        all_path.write_text(
            json.dumps(runs, ensure_ascii=False, indent=2), encoding="utf-8",
        )


def build_record(
    run: Run,
    *,
    video_path: str,
    video_type: str,
    langue: str,
    language_hint: Any,
    total_s: float,
    started_wall: float,
    status: str,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the JSON record for one ingestion."""
    steps, steps_detail = _build_steps(run)
    c = run.counters

    duration = (
        c.get("duration_from_video")
        or _probe_duration(Path(video_path))
        or c.get("duration_from_transcript")
    )
    duration = round(float(duration), 2) if duration else None

    n_chunks = (
        c.get("n_chunks_indexed")
        or c.get("n_embedded_chunks")
        or (c.get("n_speech_chunks", 0) + c.get("n_visual_chunks", 0))
        or 0
    )

    return {
        "video_id": run.video_id,
        "type": video_type,
        "langue": langue,
        "video_duration_s": duration,
        "n_chunks": int(n_chunks),
        "n_frames": int(c.get("n_frames", 0)),
        "graph_nodes": int(c.get("graph_nodes", 0)),
        "graph_edges": int(c.get("graph_edges", 0)),
        "steps": steps,
        "total_s": round(total_s, 2),
        "ingest_ratio": round(total_s / duration, 3) if duration else None,
        # ── context (not part of the required schema, useful for the paper) ──
        "status": status,
        "error": error,
        "started_at": datetime.fromtimestamp(started_wall, timezone.utc).isoformat(),
        "video_path": str(video_path),
        "language_hint": language_hint,
        "detected_language": c.get("detected_language"),
        "has_diarization": c.get("has_diarization"),
        "n_segments": int(c.get("n_segments", 0)),
        "n_speech_chunks": int(c.get("n_speech_chunks", 0)),
        "n_visual_chunks": int(c.get("n_visual_chunks", 0)),
        "graph_communities": int(c.get("graph_communities", 0)),
        "component_init_s": _COMPONENT_INIT_S,
        "profiled_steps": _PATCH_REPORT["wrapped"],
        "unprofiled_targets": _PATCH_REPORT["not_found"],
        "steps_detail": steps_detail,
    }


def write_record(record: Dict[str, Any], stats_dir: Optional[Path] = None) -> Path:
    """Write <video_id>.json and append to _all.json. Returns the per-run path."""
    out_dir = Path(stats_dir) if stats_dir else STATS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    per_video = out_dir / f"{record['video_id']}.json"
    per_video.write_text(
        json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    _append_all(record, out_dir)
    return per_video


def log_record(record: Dict[str, Any]) -> None:
    """One compact log line per step, ranked by cost."""
    total = record["total_s"] or 1.0
    ranked = sorted(record["steps"].items(), key=lambda kv: -kv[1])
    parts = [f"{n}={s:.1f}s({100*s/total:.0f}%)" for n, s in ranked if s > 0]
    logger.info(
        "profile %s [%s/%s] total=%.1fs ratio=%s | %s",
        record["video_id"], record["type"], record["langue"],
        record["total_s"],
        f"x{record['ingest_ratio']}" if record["ingest_ratio"] else "?",
        "  ".join(parts),
    )
