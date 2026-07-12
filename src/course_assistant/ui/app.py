from concurrent.futures import Future, ThreadPoolExecutor
import base64
from html import escape
from markdown_it import MarkdownIt
from pathlib import Path
import random

import streamlit as st

from course_assistant.config import DEFAULT_SHOW_SOURCES, DEFAULT_TOP_K
from course_assistant.indexing.langchain_embeddings import get_langchain_embeddings
from course_assistant.domain.models import (
    LlmProvider,
    RagAnswer,
    RagAnswerStatus,
    RagSource,
    SearchMode,
)
from course_assistant.generation.answer import should_show_sources
from course_assistant.generation.answer import answer_course_query


EXAMPLE_QUERIES = [
    "Zaujímajú ma databázy, SQL a návrh dátových modelov.",
    "Zaujíma ma deep learning.",
    "Chcem sa naučiť pracovať s dátami a digitálnym marketingom.",
]

FMFI_RED = "#b5121b"
LOGO_PATH = Path(__file__).parent / "assets" / "course_assistant_logo.svg"
MARKDOWN_RENDERER = MarkdownIt("commonmark", {"html": False, "breaks": True})
DEFAULT_REWRITE_ENABLED = False
DEFAULT_RERANK_ENABLED = True
DEFAULT_ANSWER_GENERATION_ENABLED = False
SETTINGS_DEFAULTS = {
    "settings_top_k": DEFAULT_TOP_K,
    "settings_show_sources": DEFAULT_SHOW_SOURCES,
    "settings_search_mode": SearchMode.HYBRID,
    "settings_llm_provider": LlmProvider.OLLAMA,
    "settings_rewrite_enabled": DEFAULT_REWRITE_ENABLED,
    "settings_rerank_enabled": DEFAULT_RERANK_ENABLED,
    "settings_answer_generation_enabled": DEFAULT_ANSWER_GENERATION_ENABLED,
}


@st.cache_resource
def get_warmup_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=1)


@st.cache_resource
def start_embedding_model_warmup() -> Future:
    executor = get_warmup_executor()
    return executor.submit(get_langchain_embeddings)


def ensure_embedding_model_ready() -> None:
    future = start_embedding_model_warmup()
    future.result()


@st.cache_data
def get_logo_data_uri() -> str:
    encoded_logo = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded_logo}"


def apply_theme() -> None:
    st.markdown(
        f"""
        <style>
        :root {{
            --fmfi-red: {FMFI_RED};
            --fmfi-red-dark: #8f0e15;
            --fmfi-grey-50: #fafafa;
            --fmfi-grey-100: #f3f4f6;
            --fmfi-grey-200: #e5e7eb;
            --fmfi-grey-500: #6b7280;
            --fmfi-grey-800: #1f2937;
        }}

        .stApp {{
            background: linear-gradient(180deg, #ffffff 0%, #f7f7f8 100%);
            color: var(--fmfi-grey-800);
        }}

        .stApp, .stApp p, .stApp span, .stApp label {{
            color: var(--fmfi-grey-800);
        }}

        header[data-testid="stHeader"] {{
            background: transparent;
        }}

        div[data-testid="stToolbar"] {{
            display: none;
        }}

        .block-container {{
            max-width: 980px;
            padding-top: 3.25rem;
            padding-bottom: 4rem;
        }}

        a.brand-row,
        a.brand-row:visited,
        a.brand-row:hover,
        a.brand-row:active {{
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 0.65rem;
            color: var(--fmfi-grey-500);
            font-size: 0.86rem;
            font-weight: 600;
            margin-bottom: 3rem;
            text-decoration: none;
            cursor: pointer;
        }}

        .brand-logo {{
            width: 1.15rem;
            height: 1.15rem;
            object-fit: contain;
            display: block;
        }}

        .hero-title {{
            text-align: center;
            font-size: clamp(2rem, 4vw, 3.25rem);
            font-weight: 720;
            letter-spacing: 0;
            margin-bottom: 1.5rem;
            color: #111827;
        }}

        .ask-shell,
        div[data-testid="stVerticalBlockBorderWrapper"]:has(textarea) {{
            border: 1px solid #d1d5db;
            border-radius: 28px;
            background: #f1f2f4 !important;
            box-shadow: 0 18px 55px rgba(17, 24, 39, 0.1);
            padding: 0.75rem 0.95rem 0.85rem;
            margin: 0 auto 0.8rem;
        }}

        div[data-testid="stTextArea"] > div,
        div[data-baseweb="textarea"],
        div[data-baseweb="textarea"] > div {{
            background: #f1f2f4 !important;
            border: 0 !important;
            box-shadow: none !important;
        }}

        .ask-shell textarea,
        div[data-testid="stVerticalBlockBorderWrapper"]:has(textarea) textarea,
        div[data-testid="stTextArea"] textarea,
        textarea[aria-label="Otazka"] {{
            border: 0 !important;
            box-shadow: none !important;
            background: #f1f2f4 !important;
            resize: none;
            font-size: 1rem !important;
            line-height: 1.55 !important;
            color: #111827 !important;
            caret-color: var(--fmfi-red) !important;
            -webkit-text-fill-color: #111827 !important;
            opacity: 1 !important;
        }}

        .ask-shell textarea:focus,
        div[data-testid="stVerticalBlockBorderWrapper"]:has(textarea) textarea:focus,
        div[data-testid="stTextArea"] textarea:focus,
        textarea[aria-label="Otazka"]:focus {{
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
            caret-color: var(--fmfi-red) !important;
            border: 0 !important;
            box-shadow: none !important;
        }}

        .ask-shell textarea::placeholder,
        div[data-testid="stVerticalBlockBorderWrapper"]:has(textarea) textarea::placeholder,
        div[data-testid="stTextArea"] textarea::placeholder,
        textarea[aria-label="Otazka"]::placeholder {{
            color: #6b7280 !important;
            -webkit-text-fill-color: #6b7280 !important;
            opacity: 1 !important;
        }}

        .ask-shell div[data-testid="stTextArea"] label,
        div[data-testid="stVerticalBlockBorderWrapper"]:has(textarea) div[data-testid="stTextArea"] label {{
            display: none;
        }}

        .ask-shell div[data-testid="stTextArea"],
        div[data-testid="stVerticalBlockBorderWrapper"]:has(textarea) div[data-testid="stTextArea"] {{
            margin-bottom: -0.5rem;
        }}

        div.stButton > button,
        div[data-testid="stPopover"] button,
        div[data-testid="stLinkButton"] a,
        button[data-testid="baseButton-secondary"],
        button[data-testid="stBaseButton-secondary"] {{
            border-radius: 999px;
            border: 1px solid var(--fmfi-grey-200);
            background: #ffffff !important;
            color: #374151 !important;
            min-height: 2.55rem;
            font-weight: 600;
            box-shadow: none;
        }}

        div.stButton > button *,
        div[data-testid="stPopover"] button *,
        div[data-testid="stLinkButton"] a *,
        button[data-testid="baseButton-secondary"] *,
        button[data-testid="stBaseButton-secondary"] * {{
            color: inherit !important;
            opacity: 1 !important;
        }}

        div.stButton > button:hover,
        div[data-testid="stPopover"] button:hover,
        div[data-testid="stLinkButton"] a:hover,
        button[data-testid="baseButton-secondary"]:hover,
        button[data-testid="stBaseButton-secondary"]:hover {{
            border-color: rgba(181, 18, 27, 0.42);
            color: var(--fmfi-red) !important;
            background: #fffafa !important;
        }}

        div.stButton > button[kind="primary"],
        div.stButton > button[data-testid="baseButton-primary"] {{
            background: var(--fmfi-red) !important;
            color: #ffffff !important;
            border-color: var(--fmfi-red) !important;
        }}

        div.stButton > button[kind="primary"]:hover,
        div.stButton > button[data-testid="baseButton-primary"]:hover {{
            background: var(--fmfi-red-dark) !important;
            color: #ffffff !important;
            border-color: var(--fmfi-red-dark) !important;
        }}

        div.stButton > button:disabled {{
            background: var(--fmfi-grey-100) !important;
            color: var(--fmfi-grey-500) !important;
            border-color: var(--fmfi-grey-200) !important;
            opacity: 1 !important;
        }}

        div[data-testid="stPopoverBody"] {{
            background: #ffffff !important;
            border: 1px solid var(--fmfi-grey-200) !important;
            border-radius: 16px !important;
            box-shadow: 0 18px 45px rgba(17, 24, 39, 0.12) !important;
            min-width: 22rem !important;
        }}

        div[data-baseweb="popover"]:has(div[data-testid="stPopoverBody"]),
        div[data-baseweb="popover"]:has(div[data-testid="stPopoverBody"]) > div,
        div[data-baseweb="popover"]:has(div[data-testid="stPopoverBody"]) [role="dialog"] {{
            background: transparent !important;
        }}

        div[data-testid="stPopoverBody"] > div,
        div[data-testid="stPopoverBody"] > div > div {{
            background: #ffffff !important;
            border-radius: 16px !important;
        }}

        div[data-testid="stPopoverBody"] p,
        div[data-testid="stPopoverBody"] label,
        div[data-testid="stPopoverBody"] span {{
            color: #111827 !important;
        }}

        div[data-testid="stPopoverBody"] div[data-baseweb="select"] > div {{
            background: #ffffff !important;
            border-color: var(--fmfi-grey-200) !important;
            border-radius: 12px !important;
        }}

        div[data-testid="stPopoverBody"] div[data-baseweb="select"] span {{
            color: #111827 !important;
        }}

        div[data-testid="stPopoverBody"] div[data-baseweb="select"] input,
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] [data-baseweb="tag"],
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] [data-testid="stMarkdownContainer"],
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] div[role="combobox"],
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] div[aria-selected],
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] div[role="option"] {{
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
            opacity: 1 !important;
        }}

        div[data-testid="stPopoverBody"] div[data-baseweb="select"] svg {{
            color: #6b7280 !important;
            fill: #6b7280 !important;
        }}

        div[data-testid="stPopoverBody"] div[data-baseweb="select"] > div,
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] > div > div,
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] > div > div > div,
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] > div > div > div > div,
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] > div > div > div > div > div {{
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
            opacity: 1 !important;
        }}

        div[data-testid="stPopoverBody"] div[data-baseweb="select"] [class*="placeholder"],
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] [class*="singleValue"],
        div[data-testid="stPopoverBody"] div[data-baseweb="select"] [class*="valueContainer"] {{
            color: #111827 !important;
            -webkit-text-fill-color: #111827 !important;
            opacity: 1 !important;
        }}

        div[data-testid="stPopoverBody"] div[data-testid="stSlider"] label,
        div[data-testid="stPopoverBody"] div[data-testid="stToggle"] label {{
            color: #111827 !important;
        }}

        div[data-testid="stPopoverBody"] div[data-testid="stSlider"] {{
            padding-bottom: 0.4rem;
        }}

        div[data-testid="stPopoverBody"] div[data-testid="stSlider"] [role="slider"] {{
            border: 2px solid #ffffff !important;
            box-shadow: 0 0 0 2px rgba(181, 18, 27, 0.25) !important;
        }}

        div[data-testid="stPopoverBody"] div[data-testid="stToggle"] [role="switch"] {{
            outline: 1px solid #d1d5db !important;
        }}

        .locked-mode {{
            position: relative;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            border: 1px solid #d1d5db;
            border-radius: 12px;
            background: #f3f4f6;
            color: #6b7280;
            padding: 0.7rem 0.85rem;
            font-size: 0.92rem;
            cursor: not-allowed;
        }}

        .locked-mode .lock-icon {{
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 1.55rem;
            height: 1.55rem;
            border-radius: 999px;
            background: #e5e7eb;
            color: #6b7280;
            font-size: 0.82rem;
        }}

        .locked-mode-tooltip {{
            visibility: hidden;
            opacity: 0;
            position: absolute;
            left: 0;
            right: 0;
            bottom: calc(100% + 0.5rem);
            z-index: 20;
            background: #111827;
            color: #ffffff !important;
            border-radius: 10px;
            padding: 0.65rem 0.75rem;
            font-size: 0.78rem;
            line-height: 1.35;
            box-shadow: 0 14px 35px rgba(17, 24, 39, 0.18);
            transition: opacity 120ms ease;
        }}

        .locked-mode:hover .locked-mode-tooltip {{
            visibility: visible;
            opacity: 1;
        }}

        .example-help {{
            color: var(--fmfi-grey-500);
            font-size: 0.86rem;
            margin-bottom: 0.65rem;
        }}

        div[data-testid="stPopoverBody"] div.stButton > button {{
            justify-content: flex-start;
            min-height: 3rem;
            white-space: normal;
            text-align: left;
            border-radius: 14px;
            background: #ffffff !important;
            color: #111827 !important;
        }}

        div[data-testid="stPopoverBody"] div.stButton > button:hover {{
            background: #fffafa !important;
            color: var(--fmfi-red) !important;
            border-color: rgba(181, 18, 27, 0.42) !important;
        }}

        div[data-testid="stExpander"] {{
            border: 1px solid var(--fmfi-grey-200) !important;
            border-radius: 14px !important;
            background: #ffffff !important;
            box-shadow: 0 8px 24px rgba(17, 24, 39, 0.04);
            margin-bottom: 0.65rem;
        }}

        div[data-testid="stExpander"] details {{
            background: #ffffff !important;
            border-radius: 14px !important;
        }}

        div[data-testid="stExpander"] summary {{
            background: #ffffff !important;
            color: #111827 !important;
            border-radius: 14px !important;
            min-height: 3rem;
        }}

        div[data-testid="stExpander"] summary:hover {{
            background: #fffafa !important;
            color: var(--fmfi-red) !important;
        }}

        div[data-testid="stExpander"] summary * {{
            color: inherit !important;
            opacity: 1 !important;
        }}

        div[data-testid="stExpander"] [data-testid="stExpanderDetails"] {{
            background: #ffffff !important;
            color: #111827 !important;
        }}

        .answer-card {{
            margin-top: 2.2rem;
            border: 1px solid var(--fmfi-grey-200);
            border-left: 5px solid var(--fmfi-red);
            border-radius: 14px;
            background: #ffffff;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 12px 35px rgba(17, 24, 39, 0.06);
        }}

        div[data-testid="stVerticalBlockBorderWrapper"]:has(.answer-card-marker) {{
            margin-top: 2.2rem;
            border: 1px solid var(--fmfi-grey-200) !important;
            border-left: 5px solid var(--fmfi-red) !important;
            border-radius: 14px !important;
            background: #ffffff !important;
            padding: 1.25rem 1.35rem !important;
            box-shadow: 0 12px 35px rgba(17, 24, 39, 0.06);
        }}

        .answer-card-marker {{
            display: none;
        }}

        .answer-label {{
            color: var(--fmfi-red);
            font-weight: 700;
            font-size: 0.82rem;
            text-transform: uppercase;
            margin-bottom: 0.6rem;
        }}

        .answer-body > :first-child {{
            margin-top: 0;
        }}

        .answer-body > :last-child {{
            margin-bottom: 0;
        }}

        .answer-body h1,
        .answer-body h2,
        .answer-body h3,
        .answer-body h4 {{
            color: #111827;
            margin-top: 1.25rem;
            margin-bottom: 0.55rem;
            font-weight: 700;
            letter-spacing: 0;
        }}

        .answer-body p,
        .answer-body li {{
            color: #1f2937;
            line-height: 1.6;
        }}

        .answer-body ul,
        .answer-body ol {{
            margin-top: 0.45rem;
            margin-bottom: 0.9rem;
            padding-left: 1.35rem;
        }}

        .answer-body li + li {{
            margin-top: 0.28rem;
        }}

        .answer-body strong {{
            color: #111827;
            font-weight: 700;
        }}

        .meta-pill {{
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            background: var(--fmfi-grey-100);
            border: 1px solid var(--fmfi-grey-200);
            padding: 0.35rem 0.65rem;
            color: var(--fmfi-grey-500);
            font-size: 0.78rem;
            margin-top: 0.8rem;
        }}

        .source-heading {{
            margin-top: 1.8rem;
            margin-bottom: 0.6rem;
            font-size: 1.15rem;
            font-weight: 700;
        }}

        .source-table {{
            margin-bottom: 0.8rem;
        }}

        .footer-note {{
            text-align: center;
            margin-top: 2.4rem;
            color: var(--fmfi-grey-500);
            font-size: 0.8rem;
        }}

        .loading-card {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-top: 1.4rem;
            border: 1px solid var(--fmfi-grey-200);
            border-radius: 999px;
            background: #ffffff;
            padding: 0.85rem 1rem;
            box-shadow: 0 12px 35px rgba(17, 24, 39, 0.06);
            color: var(--fmfi-grey-800);
            font-weight: 600;
        }}

        .loading-dot {{
            position: relative;
            width: 0.72rem;
            height: 0.72rem;
            border-radius: 999px;
            background: var(--fmfi-red);
            flex: 0 0 auto;
        }}

        .loading-dot::after {{
            content: "";
            position: absolute;
            inset: -0.45rem;
            border-radius: 999px;
            background: rgba(181, 18, 27, 0.18);
            animation: pulse-ring 1.15s ease-out infinite;
        }}

        @keyframes pulse-ring {{
            0% {{
                transform: scale(0.55);
                opacity: 0.9;
            }}
            70% {{
                transform: scale(1.45);
                opacity: 0;
            }}
            100% {{
                transform: scale(1.45);
                opacity: 0;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    if "query" not in st.session_state:
        st.session_state.query = ""
    if "pending_query" not in st.session_state:
        st.session_state.pending_query = None
    if "last_answer" not in st.session_state:
        st.session_state.last_answer = None
    if "executed_request_params" not in st.session_state:
        st.session_state.executed_request_params = None
    if "pending_request_params" not in st.session_state:
        st.session_state.pending_request_params = None
    if "request_phase" not in st.session_state:
        st.session_state.request_phase = "idle"
    if "example_placeholder" not in st.session_state:
        st.session_state.example_placeholder = random.choice(EXAMPLE_QUERIES)
    normalize_settings_state()


def normalize_enum_setting(setting_key: str, enum_cls, default_value) -> None:
    raw_value = st.session_state.get(setting_key, default_value)
    if isinstance(raw_value, enum_cls):
        st.session_state[setting_key] = raw_value
        return

    try:
        st.session_state[setting_key] = enum_cls(str(raw_value).strip().lower())
    except (TypeError, ValueError):
        st.session_state[setting_key] = default_value


def normalize_bool_setting(setting_key: str, default_value: bool) -> None:
    raw_value = st.session_state.get(setting_key, default_value)
    if isinstance(raw_value, bool):
        st.session_state[setting_key] = raw_value
        return

    if isinstance(raw_value, str):
        lowered = raw_value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            st.session_state[setting_key] = True
            return
        if lowered in {"false", "0", "no", "off"}:
            st.session_state[setting_key] = False
            return

    st.session_state[setting_key] = default_value


def normalize_int_setting(
    setting_key: str,
    default_value: int,
    minimum: int,
    maximum: int,
) -> None:
    raw_value = st.session_state.get(setting_key, default_value)
    try:
        parsed_value = int(raw_value)
    except (TypeError, ValueError):
        st.session_state[setting_key] = default_value
        return

    st.session_state[setting_key] = min(max(parsed_value, minimum), maximum)


def normalize_settings_state() -> None:
    normalize_int_setting(
        "settings_top_k",
        default_value=SETTINGS_DEFAULTS["settings_top_k"],
        minimum=1,
        maximum=8,
    )
    normalize_bool_setting(
        "settings_show_sources",
        default_value=SETTINGS_DEFAULTS["settings_show_sources"],
    )
    normalize_enum_setting(
        "settings_search_mode",
        SearchMode,
        SETTINGS_DEFAULTS["settings_search_mode"],
    )
    normalize_enum_setting(
        "settings_llm_provider",
        LlmProvider,
        SETTINGS_DEFAULTS["settings_llm_provider"],
    )
    normalize_bool_setting(
        "settings_rewrite_enabled",
        default_value=SETTINGS_DEFAULTS["settings_rewrite_enabled"],
    )
    normalize_bool_setting(
        "settings_rerank_enabled",
        default_value=SETTINGS_DEFAULTS["settings_rerank_enabled"],
    )
    normalize_bool_setting(
        "settings_answer_generation_enabled",
        default_value=SETTINGS_DEFAULTS["settings_answer_generation_enabled"],
    )


def apply_pending_query() -> None:
    if st.session_state.pending_query:
        st.session_state.query = st.session_state.pending_query
        st.session_state.pending_query = None


def queue_example(example: str) -> None:
    st.session_state.pending_query = example


def render_brand() -> None:
    logo_data_uri = get_logo_data_uri()
    st.markdown(
        f"""
        <a href="/" class="brand-row">
            <img class="brand-logo" src="{logo_data_uri}" alt="Course Assistant logo" />
            <span>FMFI UK | Course Assistant</span>
        </a>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<h1 class="hero-title">Čo sa chceš naučiť?</h1>',
        unsafe_allow_html=True,
    )


def search_mode_label(search_mode: SearchMode) -> str:
    return {
        SearchMode.HYBRID: "Hybridne vyhladavanie",
        SearchMode.VECTOR: "Semanticke vyhladavanie",
        SearchMode.BM25: "BM25 vyhladavanie",
    }[search_mode]


def llm_provider_label(llm_provider: LlmProvider) -> str:
    return {
        LlmProvider.OPENROUTER: "OpenRouter",
        LlmProvider.OLLAMA: "Ollama",
    }[llm_provider]


def current_request_params(answer_generation_enabled: bool | None = None) -> dict[str, object]:
    return {
        "query": st.session_state.query.strip(),
        "top_k": st.session_state.settings_top_k,
        "show_sources": st.session_state.settings_show_sources,
        "search_mode": st.session_state.settings_search_mode,
        "llm_provider": st.session_state.settings_llm_provider,
        "rewrite_enabled": st.session_state.settings_rewrite_enabled,
        "rerank_enabled": st.session_state.settings_rerank_enabled,
        "answer_generation_enabled": (
            st.session_state.settings_answer_generation_enabled
            if answer_generation_enabled is None
            else answer_generation_enabled
        ),
    }


def render_search_settings() -> tuple[int, bool, SearchMode, LlmProvider, bool, bool, bool]:
    with st.popover("Nastavenia", use_container_width=True):
        top_k = st.slider(
            "Maximum predmetov",
            min_value=1,
            max_value=8,
            step=1,
            key="settings_top_k",
            help="Maximalny pocet relevantnych predmetov, ktore sa pouziju ako kontext.",
        )
        show_sources = st.toggle(
            "Zobrazit zdroje",
            key="settings_show_sources",
            help="Zdroje sa zobrazia iba pri odpovedi so zdrojmi alebo pri zlyhani LLM.",
        )
        search_mode = st.selectbox(
            "Rezim",
            options=[
                SearchMode.HYBRID,
                SearchMode.VECTOR,
                SearchMode.BM25,
            ],
            key="settings_search_mode",
            format_func=search_mode_label,
            help="Vyber sposob vyhladavania predmetov.",
        )
        llm_provider = st.selectbox(
            "LLM provider",
            options=[
                LlmProvider.OLLAMA,
                LlmProvider.OPENROUTER
            ],
            key="settings_llm_provider",
            format_func=llm_provider_label,
            help="Primarny provider pre rewrite, rerank a answer generation.",
        )
        rewrite_enabled = st.toggle(
            "Rewrite query",
            key="settings_rewrite_enabled",
            help="Ak rewrite zlyha, pouzije sa povodny dopyt.",
        )
        rerank_enabled = st.toggle(
            "LLM rerank",
            key="settings_rerank_enabled",
            help="Ak rerank zlyha, ponecha sa povodne zoradenie retrievera.",
        )
        answer_generation_enabled = st.toggle(
            "Generovat odpoved",
            key="settings_answer_generation_enabled",
            help="Ak je vypnute, zobrazia sa iba zoradene predmety.",
        )

    return (
        top_k,
        show_sources,
        search_mode,
        llm_provider,
        rewrite_enabled,
        rerank_enabled,
        answer_generation_enabled,
    )


def render_example_buttons() -> None:
    with st.popover("Príklady", use_container_width=True):
        st.markdown(
            '<div class="example-help">Vyber si vzorovú otázku.</div>',
            unsafe_allow_html=True,
        )
        for index, example in enumerate(EXAMPLE_QUERIES, start=1):
            st.button(
                example,
                key=f"example_{index}",
                on_click=queue_example,
                args=(example,),
                use_container_width=True,
            )


def render_sources(answer: RagAnswer) -> None:
    if not answer.sources:
        return

    st.markdown('<div class="source-heading">Odporúčané predmety</div>', unsafe_allow_html=True)

    relevance_order = {
        "high": 0,
        "medium": 1,
        "irrelevant": 2,
    }
    sorted_sources = sorted(
        answer.sources,
        key=lambda source: (
            relevance_order.get(source.relevance_label.value, 3)
            if source.relevance_label
            else 3,
            -source.score,
        ),
    )

    for index, source in enumerate(sorted_sources):
        label_parts = [part for part in [source.code, source.title] if part]
        label = " | ".join(label_parts) or source.course_id

        with st.expander(label, key=f"source-expander-{index}-{source.course_id}"):
            st.write(f"**Course ID:** {source.course_id}")
            st.write(f"**Fakulta:** {source.faculty or 'Nie je dostupné'}")
            st.write(
                f"**Kredity:** "
                f"{source.credits if source.credits is not None else 'Nie je dostupné'}"
            )
            st.write(f"**Stupeň štúdia:** {source.study_level or 'Nie je dostupné'}")
            #st.write(f"**Skóre podobnosti:** {source.score:.3f}")
            if source.relevance_label:
                st.write(f"**Relevancia:** {source.relevance_label.value}")

            if source.source_url:
                st.link_button("Otvoriť zdrojovú stránku", source.source_url)

    st.markdown('<div class="source-list-end" aria-hidden="true"></div>', unsafe_allow_html=True)


def render_generate_answer_cta() -> None:
    request_params = st.session_state.executed_request_params
    if not request_params:
        return

    left_spacer, cta_col, right_spacer = st.columns([1.2, 2.6, 1.2])
    with cta_col:
        if st.session_state.request_phase == "generating_from_sources":
            st.markdown(
                """
                <div class="loading-card">
                    <span class="loading-dot"></span>
                    <span>Generujem odpoveď...</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif st.button(
            "Vygenerovať odpoveď z týchto predmetov",
            type="primary",
            use_container_width=True,
            key="generate_answer_cta",
        ):
            pending_request = dict(request_params)
            pending_request["answer_generation_enabled"] = True
            st.session_state.pending_request_params = pending_request
            st.session_state.request_phase = "generating_from_sources"
            st.rerun()


def render_answer(answer: RagAnswer, show_sources: bool) -> None:
    answer_html = MARKDOWN_RENDERER.render(answer.answer).strip()
    model_label = escape(answer.model_used or "none")
    status_label = escape(answer.status.value)

    st.markdown(
        f"""
        <section class="answer-card">
            <div class="answer-label">Odpoveď</div>
            <div class="answer-body">{answer_html}</div>
            <div class="meta-pill">status: {status_label} | model: {model_label}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )

    if answer.status == RagAnswerStatus.RESULTS_ONLY:
        render_generate_answer_cta()

    if show_sources and should_show_sources(answer):
        render_sources(answer)


def submit_query(
    request_params: dict[str, object],
    loading_label: str | None = None,
    show_loading_card: bool = True,
) -> None:
    loading_placeholder = st.empty() if show_loading_card else None
    st.session_state.executed_request_params = dict(request_params)

    display_while_waiting = loading_label or (
        "Vyhľadávam predmety a generujem odpoveď..."
        if bool(request_params["answer_generation_enabled"])
        else "Vyhľadávam predmety..."
    )

    if loading_placeholder is not None:
        loading_placeholder.markdown(
            f"""
            <div class="loading-card">
                <span class="loading-dot"></span>
                <span>{display_while_waiting}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    try:
        if request_params["search_mode"] != SearchMode.BM25:
            ensure_embedding_model_ready()
        st.session_state.last_answer = answer_course_query(
            str(request_params["query"]),
            top_k=int(request_params["top_k"]),
            search_mode=request_params["search_mode"],
            llm_provider=request_params["llm_provider"],
            rewrite_enabled=bool(request_params["rewrite_enabled"]),
            rerank_enabled=bool(request_params["rerank_enabled"]),
            answer_generation_enabled=bool(request_params["answer_generation_enabled"]),
        )
    finally:
        if loading_placeholder is not None:
            loading_placeholder.empty()


def main() -> None:
    st.set_page_config(
        page_title="Course Assistant",
        page_icon="CA",
        layout="wide",
    )
    st.set_option("client.showSidebarNavigation", False)

    init_session_state()
    apply_pending_query()
    start_embedding_model_warmup()
    apply_theme()

    render_brand()

    left_margin, center, right_margin = st.columns([1, 8, 1])
    with center:
        ask_container = st.container(border=True)
        with ask_container:
            st.text_area(
                "Otazka",
                key="query",
                placeholder="Napríklad: " + st.session_state.example_placeholder,
                height=105,
                label_visibility="collapsed",
            )

            (
                controls_examples,
                controls_settings,
                controls_spacer,
                controls_send,
            ) = st.columns(
                [1.8, 2.05, 3.1, 1.15],
                vertical_alignment="center",
            )
            with controls_examples:
                render_example_buttons()
            with controls_settings:
                (
                    top_k,
                    show_sources,
                    search_mode,
                    llm_provider,
                    rewrite_enabled,
                    rerank_enabled,
                    answer_generation_enabled,
                ) = render_search_settings()
            with controls_send:
                submitted = st.button("Poslať", type="primary", use_container_width=True)

        query = st.session_state.query.strip()
        if submitted:
            if not query:
                st.warning("Najprv napíš, čo sa chceš naučiť.")
            else:
                try:
                    submit_query(current_request_params())
                except Exception as error:
                    st.error("Nepodarilo sa vygenerovať odpoveď.")
                    st.exception(error)

        if st.session_state.last_answer is not None:
            render_answer(st.session_state.last_answer, show_sources=show_sources)

        if (
            st.session_state.request_phase == "generating_from_sources"
            and st.session_state.pending_request_params
        ):
            request_params = dict(st.session_state.pending_request_params)
            try:
                submit_query(
                    request_params=request_params,
                    loading_label="Generujem odpoveď...",
                    show_loading_card=False,
                )
            finally:
                st.session_state.pending_request_params = None
                st.session_state.request_phase = "idle"
            st.rerun()

    st.markdown(
        """
        <div class="footer-note">
            © 2026 Tomas Belak · 
            <a href="/o_projekte" target="_self">O projekte</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
