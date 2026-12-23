"""
Application configuration and pipeline profiles.

Profiles: FAST, ACCURATE
"""

from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def semark_env(name: str) -> AliasChoices:
    """Prefer SEMARK_* settings while accepting legacy DOC_PARSER_* names."""

    return AliasChoices(f"SEMARK_{name}", f"DOC_PARSER_{name}")


class MinerUMethod(StrEnum):
    AUTO = "auto"
    TXT = "txt"
    OCR = "ocr"


class MinerUBackend(StrEnum):
    PIPELINE = "pipeline"
    HYBRID_AUTO_ENGINE = "hybrid-auto-engine"
    HYBRID_HTTP_CLIENT = "hybrid-http-client"
    VLM_AUTO_ENGINE = "vlm-auto-engine"
    VLM_HTTP_CLIENT = "vlm-http-client"


class MinerUEffort(StrEnum):
    """Parsing effort for MinerU hybrid-* backends (`mineru --effort`).

    Hybrid-backend-only knob (mineru >= 3.3). MEDIUM (MinerU's own default)
    skips image/chart analysis; HIGH enables it for maximum quality.
    """

    MEDIUM = "medium"
    HIGH = "high"


class SemanticOutputLanguage(StrEnum):
    """Language for generated semantic/RAG scaffolding."""

    AUTO = "auto"
    ZH_TW = "zh-TW"
    EN = "en"


class MinerUConfig(BaseModel):
    """MinerU CLI configuration - maps to CLI arguments."""

    method: MinerUMethod = MinerUMethod.AUTO
    backend: MinerUBackend = MinerUBackend.HYBRID_AUTO_ENGINE
    # Hybrid-backend-only (`--effort`, mineru >= 3.3): None omits the flag so
    # MinerU applies its own default (medium). Ignored for non-hybrid backends.
    effort: MinerUEffort | None = None
    lang: str = "chinese_cht"
    table: bool = True
    formula: bool = True
    start_page: int | None = None
    end_page: int | None = None
    api_url: str | None = None  # Existing mineru-api / mineru-router URL
    vlm_url: str | None = None  # OpenAI-compatible URL for *-http-client backends
    vlm_model_name: str | None = None
    vlm_api_key: str | None = None
    model_source: str | None = None  # huggingface | modelscope | local

    # Environment variables for MinerU
    pdf_render_timeout: int = 300
    pdf_render_threads: int | None = 4
    table_merge_enable: bool = True
    processing_window_size: int | None = None
    api_max_concurrent_requests: int | None = None
    local_api_startup_timeout_seconds: int | None = 300
    task_result_timeout_seconds: int | None = 3600
    task_result_download_timeout_seconds: int | None = 600
    intra_op_threads: int | None = None
    inter_op_threads: int | None = None


class HTMLExtractor(StrEnum):
    MAGIC_HTML = "magic-html"
    DRIPPER = "dripper"


class HTMLConfig(BaseModel):
    """HTML parser configuration."""

    extractor: HTMLExtractor = HTMLExtractor.MAGIC_HTML
    dripper_endpoint: str | None = None  # FastAPI server URL for dripper


class VLMDecodeParams(BaseModel):
    """VLM decoding parameters."""

    temperature: float = Field(default=0.2, ge=0, le=2)
    top_p: float = Field(default=0.8, ge=0, le=1)
    top_k: int | None = None
    max_tokens: int = Field(default=1024, ge=1, le=131072)  # Up to 128K for modern VLMs
    repetition_penalty: float = Field(default=1.0, ge=1, le=2)


class VLMApiMode(StrEnum):
    """VLM API mode."""

    OLLAMA = "ollama"
    VLLM = "vllm"
    LMDEPLOY = "lmdeploy"
    OPENAI = "openai"


class VLMImageMode(StrEnum):
    """How to send images to VLM."""

    DATA_URI = "data_uri"  # Base64 encoded in message
    STATIC_URL = "static_url"  # URL to static file server


class VLMConfig(BaseModel):
    """VLM adapter configuration - OpenAI-compatible interface."""

    base_url: str = "http://localhost:11434/v1"  # Ollama default
    api_key: str = "ollama"  # Ollama doesn't require key
    model: str = "qwen2.5-vl:7b"
    api_mode: VLMApiMode = VLMApiMode.OLLAMA
    decode_params: VLMDecodeParams = Field(default_factory=VLMDecodeParams)
    request_timeout_seconds: float = 180.0

    # vLLM specific
    chat_template: str | None = None  # Path or name for vLLM chat template

    # Image transfer
    image_mode: VLMImageMode = VLMImageMode.DATA_URI  # Universally safe; static URL requires an endpoint that fetches remote URLs
    static_url_base: str = "http://localhost:8585/api/assets"  # Backend asset URL

    # Vision options
    crop_padding: int = 10  # pixels
    include_page_thumbnail: bool = False
    # qwen3-vl spends one visual token per 32x32 px and never enlarges an image,
    # so a small figure's text is a fraction of a token tall and gets guessed.
    # Figures under this area are enlarged (up to 6x) before sending; 0 = off.
    figure_target_pixels: int = 3_000_000
    form_mode: Literal["page", "block"] = "page"

    # JSON schema strict mode (Ollama/vLLM structured outputs)
    # When True, uses response_format with JSON schema to constrain output
    use_json_schema: bool = True  # Adapter retries without the constraint if the provider rejects it

    # Capability probe cache
    probe_result: dict[str, Any] | None = None
    probe_timestamp: str | None = None


class EnrichConfig(BaseModel):
    """Enrichment stage configuration."""

    enable_vlm: bool = True  # Master switch for VLM enrichment

    # VLM enrichment switches (only effective when enable_vlm=True)
    vlm_enrich_forms: bool = True  # Form field extraction + filling guide
    vlm_enrich_figures: bool = True  # Figure/diagram captioning
    vlm_enrich_tables: bool = False  # Table summarization (expensive)
    # Re-read tables whose parsed cell boundaries look collapsed. Independent of
    # vlm_enrich_tables: that switch buys summaries for tables that parsed fine,
    # this one repairs tables that did not, and only those — 26 of 128 tables in
    # the reference corpus, so the cost is bounded by how badly the parse failed.
    vlm_repair_collapsed_tables: bool = True

    # Gating heuristics for forms
    form_filename_patterns: list[str] = Field(
        default_factory=lambda: [
            "申請", "申請書", "申請表", "表單", "請假", "加班", "進修", "附件",
            "form", "application", "authorization", "authorisation", "consent", "request",
            "claim", "transcript", "tax", "irs", "ssa",
        ]
    )
    min_text_ratio_for_vlm: float = 0.3  # pages with less text are candidates

    # Scanned visual pages (pages dominated by IMAGE blocks with little
    # machine text, e.g. fully scanned PDFs) are routed through the same
    # full-page form_asset VLM flow as detected form pages.
    scanned_page_vlm_budget: int = 8  # Max scanned pages enriched per document (0 disables)

    # VLM gating for tables (only when vlm_enrich_tables=True)
    table_vlm_budget: int = 10  # Max tables to process per document (0=unlimited)
    table_min_cells: int = 4  # Skip tiny tables (rows*cols < this)
    table_max_cells: int = 200  # Large tables will be truncated (not skipped)

    # Table truncation settings (for large tables exceeding max_cells)
    table_truncate_head_rows: int = 10  # Keep first N data rows
    table_truncate_tail_rows: int = 5  # Keep last N data rows

    # Layout table detection thresholds
    table_layout_min_ratio: float = 0.3  # Tables with lower non_empty_ratio are considered layout
    table_layout_min_chars_per_cell: float = 2.0  # Tables with fewer chars per cell are layout


class PackageConfig(BaseModel):
    """Package stage configuration."""

    generate_dataset_md: bool = True
    generate_rag_md: bool = True
    generate_chunks: bool = True
    semantic_output_language: SemanticOutputLanguage = SemanticOutputLanguage.AUTO
    enable_semantic_repair: bool = True
    # Deterministic masking of transcribed personal content (mail-list lines,
    # domain-account ids) in VLM output. The enrichment prompt already asks
    # the model to skip such content, but compliance is probabilistic.
    scrub_private_info: bool = True

    # Chunk settings
    chunk_max_tokens: int = 512
    chunk_overlap_tokens: int = 50


# Counts of model calls and repair actions are not limited by default (decided 2026-10-06):
# each problem's planned methods bound the work, and the document's time limit caps it.
NO_COUNT_LIMIT = 1_000_000
DOCUMENT_TIME_LIMIT_SECONDS = 6 * 3600


class AgenticConfig(BaseModel):
    """Source review is on for new runs; each problem tries its planned methods within six hours of review per document."""
    mode: Literal["off", "shadow", "apply"] = "apply"
    max_actions: int = Field(default=NO_COUNT_LIMIT, ge=0)
    max_attempts_per_block: int = Field(default=2, ge=1, le=3)
    max_model_calls: int = Field(default=NO_COUNT_LIMIT, ge=0)
    # The review and its repairs; parse and drafts are not counted (since 2026-10-15).
    max_seconds: float = Field(default=DOCUMENT_TIME_LIMIT_SECONDS, gt=0, le=DOCUMENT_TIME_LIMIT_SECONDS)
    # Page-scaled call/time budgets of runs created before 2026-10-06; new runs use the time limit only.
    adaptive_budget: bool = False
    max_output_tokens: int = Field(default=4096, ge=256, le=4096)
    recovery_enabled: bool = True
    max_recovery_actions: int = Field(default=NO_COUNT_LIMIT, ge=0)
    max_recovery_attempts_per_issue: int = Field(default=3, ge=1, le=4)
    recovery_reserve_calls: int = Field(default=12, ge=0, le=40)
    recovery_reserve_seconds: float = Field(default=600.0, ge=0, le=1800)
    # Share of the review's time the first audit of every page leaves to repairs (decided 2026-10-15):
    # in the 5 reports rerun on v20.22 the first audit used almost all of it, and 325 of 338 issues
    # were never tried. Pages it could not reach are audited after the repairs if time is left.
    recovery_reserve_share: float = Field(default=0.25, ge=0, le=0.5)
    # Pages audited at once. A server that batches requests finishes several sooner than one after
    # another; Ollama answers one at a time, so a review on Ollama keeps to one (2026-12-23).
    review_concurrency: int = Field(default=4, ge=1, le=8)
    # A repair starts only where something other than the drafting model says what is wrong
    # (decided 2026-12-22); off, a model plans repairs for every problem a review names.
    repair_needs_evidence: bool = True
    # A native Word document's pictures are read by three readers (the draft, the review model, PaddleOCR):
    # the draft is corrected where both others read it otherwise, each picture is judged line by line, and
    # a page whose text the Word text layer proves gets no page audit and no repair (2026-12-23: one
    # 61-page report took 5 h 15 min of review, 111 minutes of it on 29 repairs of which none was kept).
    # Off, or for a PDF, every page is audited by the review model as before.
    cross_reading: bool = True


class PipelineConfig(BaseModel):
    """Complete pipeline configuration."""

    mineru: MinerUConfig = Field(default_factory=MinerUConfig)
    html: HTMLConfig = Field(default_factory=HTMLConfig)
    vlm: VLMConfig = Field(default_factory=VLMConfig)
    review_vlm: VLMConfig = Field(default_factory=VLMConfig)
    enrich: EnrichConfig = Field(default_factory=EnrichConfig)
    package: PackageConfig = Field(default_factory=PackageConfig)
    agentic: AgenticConfig = Field(default_factory=AgenticConfig)


class ProfileName(StrEnum):
    FAST = "fast"
    ACCURATE = "accurate"


# Built-in profiles
PROFILES: dict[ProfileName, PipelineConfig] = {
    ProfileName.FAST: PipelineConfig(
        mineru=MinerUConfig(
            method=MinerUMethod.AUTO,
            backend=MinerUBackend.PIPELINE,
            table=True,
            formula=False,
        ),
        enrich=EnrichConfig(
            enable_vlm=False,  # Skip VLM in fast mode
            vlm_enrich_forms=True,  # Would run if enable_vlm was True
            vlm_enrich_figures=False,
            vlm_enrich_tables=False,
        ),
    ),
    ProfileName.ACCURATE: PipelineConfig(
        mineru=MinerUConfig(
            # AUTO preserves the exact text layer of born-digital PDFs; forcing
            # OCR re-recognizes clean text and injects recognition errors.
            method=MinerUMethod.AUTO,
            backend=MinerUBackend.PIPELINE,
            table=True,
            formula=True,
        ),
        enrich=EnrichConfig(
            enable_vlm=True,
            vlm_enrich_forms=True,
            vlm_enrich_figures=True,
            vlm_enrich_tables=False,
            # Keep table VLM off by default; deterministic row-level serialization is faster and more stable.
            table_vlm_budget=5,
            table_max_cells=300,  # Allow larger tables with truncation
            table_truncate_head_rows=15,  # Keep more context
            table_truncate_tail_rows=10,
        ),
    ),
}


class Settings(BaseSettings):
    """Application settings from environment variables."""

    # Operator-owned runtime; never a model-supplied executable.
    ocr_python_path: str = Field(default="", validation_alias=semark_env("OCR_PYTHON_PATH"))
    ocr_model_cache: str = Field(default="", validation_alias=semark_env("OCR_MODEL_CACHE"))

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
        populate_by_name=True,
    )

    # Paths
    workspace_path: Path = Field(default=Path("workspace"), validation_alias=semark_env("WORKSPACE_PATH"))
    database_path: Path = Field(default=Path("workspace/doc_parser.db"), validation_alias=semark_env("DATABASE_PATH"))

    # Server
    host: str = Field(default="127.0.0.1", validation_alias=semark_env("HOST"))
    port: int = Field(default=8000, validation_alias=semark_env("PORT"))
    debug: bool = Field(default=False, validation_alias=semark_env("DEBUG"))
    enable_local_path_ingest: bool = Field(default=False, validation_alias=semark_env("ENABLE_LOCAL_PATH_INGEST"))
    cors_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:5070",
            "http://127.0.0.1:5070",
        ],
        validation_alias=semark_env("CORS_ORIGINS"),
    )
    cors_allow_private_lan: bool = Field(default=False, validation_alias=semark_env("CORS_ALLOW_PRIVATE_LAN"))

    # Default profile
    default_profile: ProfileName = Field(default=ProfileName.ACCURATE, validation_alias=semark_env("DEFAULT_PROFILE"))

    # MinerU
    mineru_cli_path: str = Field(default="mineru", validation_alias=semark_env("MINERU_CLI_PATH"))  # Assumes in PATH
    mineru_model_source: str = Field(default="huggingface", validation_alias=semark_env("MINERU_MODEL_SOURCE"))
    mineru_api_url: str | None = Field(default=None, validation_alias=semark_env("MINERU_API_URL"))
    mineru_vlm_url: str | None = Field(default=None, validation_alias=semark_env("MINERU_VLM_URL"))
    mineru_vlm_model_name: str | None = Field(default=None, validation_alias=semark_env("MINERU_VLM_MODEL_NAME"))
    mineru_vlm_api_key: str | None = Field(default=None, validation_alias=semark_env("MINERU_VLM_API_KEY"))

    # VLM defaults (can be overridden per-run)
    vlm_base_url: str = Field(default="http://localhost:11434/v1", validation_alias=semark_env("VLM_BASE_URL"))
    vlm_api_key: str = Field(default="ollama", validation_alias=semark_env("VLM_API_KEY"))
    vlm_model: str = Field(default="qwen2.5-vl:7b", validation_alias=semark_env("VLM_MODEL"))

    # Reviewer VLM defaults. Leave unset to reuse the enrichment VLM.
    review_vlm_base_url: str | None = Field(default=None, validation_alias=semark_env("REVIEW_VLM_BASE_URL"))
    review_vlm_api_key: str | None = Field(default=None, validation_alias=semark_env("REVIEW_VLM_API_KEY"))
    review_vlm_model: str | None = Field(default=None, validation_alias=semark_env("REVIEW_VLM_MODEL"))
    # Text-only reviewer models (e.g. DeepSeek-V4) reject image input; set false
    # so the semantic-repair reviewer runs on text evidence alone.
    review_send_page_image: bool = Field(default=True, validation_alias=semark_env("REVIEW_SEND_PAGE_IMAGE"))

    @property
    def store_path(self) -> Path:
        return self.workspace_path / "store"

    @property
    def docs_path(self) -> Path:
        return self.store_path / "docs"

    def get_doc_path(self, doc_id: str) -> Path:
        return self.docs_path / doc_id

    def get_run_path(self, doc_id: str, run_id: str) -> Path:
        return self.get_doc_path(doc_id) / "runs" / run_id

    def get_published_run_path(self, doc_id: str, run_id: str) -> Path:
        root = self.get_run_path(doc_id, run_id)
        current = root / "current"
        if current.is_symlink():
            resolved = current.resolve()
            if not resolved.is_relative_to((root / "revisions").resolve()):
                raise ValueError("Published revision escapes run directory")
            return resolved
        return root


# Global settings instance
settings = Settings()
