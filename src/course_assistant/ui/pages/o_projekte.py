import base64
import csv
from datetime import datetime
from pathlib import Path

import streamlit as st

from course_assistant.config import PROCESSED_DATA_DIR
from course_assistant.ingestion.io import load_courses_jsonl


FMFI_RED = "#b5121b"
LOGO_PATH = Path(__file__).parents[1] / "assets" / "course_assistant_logo.svg"
COURSES_PATH = PROCESSED_DATA_DIR / "courses.jsonl"
README_URL = "https://github.com/tomasbelak24/lc-course-assistant/blob/main/README.md"
RETRIEVAL_EVAL_PATH = Path("data/evaluation/results/retrieval_eval_summary.csv")
ANSWER_EVAL_PATH = Path("data/evaluation/results/answer_eval_review.csv")
MAGISTER_PROGRAMS = [
    ("Informatika", "mINF", "https://sluzby.fmph.uniba.sk/infolist/sk/sp_mINF.html"),
    ("Aplikovaná informatika", "mAIN", "https://sluzby.fmph.uniba.sk/infolist/sk/sp_mAIN.html"),
    ("Kognitívna veda", "mIKVa", "https://sluzby.fmph.uniba.sk/infolist/en/sp_mIKVa.html"),
    ("Matematika", "mMAT", "https://sluzby.fmph.uniba.sk/infolist/sk/sp_mMAT.html"),
    ("Pravdepodobnosť a matematická štatistika", "mPMS", "https://sluzby.fmph.uniba.sk/infolist/sk/sp_mPMS.html"),
    ("Počítačová grafika a geometria", "mMPG", "https://sluzby.fmph.uniba.sk/infolist/sk/sp_mMPG.html"),
    ("Ekonomická a finančná matematika a modelovanie", "mEMM", "https://sluzby.fmph.uniba.sk/infolist/sk/sp_mEMM.html"),
]


@st.cache_data
def get_logo_data_uri() -> str:
    encoded_logo = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded_logo}"


@st.cache_data
def get_indexed_course_count() -> int:
    return len(load_courses_jsonl(COURSES_PATH))


@st.cache_data
def get_courses_last_updated_label() -> str:
    modified_at = datetime.fromtimestamp(COURSES_PATH.stat().st_mtime)
    return modified_at.strftime("%d.%m.%Y %H:%M")


@st.cache_data
def get_best_retrieval_eval_row() -> dict[str, str]:
    with RETRIEVAL_EVAL_PATH.open("r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    best_row = max(rows, key=lambda row: float(row["avg_recall_at_5"]))
    return best_row


@st.cache_data
def get_answer_eval_summary() -> dict[str, float]:
    metrics = ("groundedness", "correctness", "coverage", "clarity")
    values: dict[str, list[float]] = {metric: [] for metric in metrics}

    with ANSWER_EVAL_PATH.open("r", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            for metric in metrics:
                raw_value = row.get(metric, "").strip()
                if raw_value:
                    values[metric].append(float(raw_value))

    return {
        metric: sum(metric_values) / len(metric_values)
        for metric, metric_values in values.items()
        if metric_values
    }


def apply_theme() -> None:
    st.markdown(
        f"""
        <style>
        :root {{
            --fmfi-red: {FMFI_RED};
            --fmfi-grey-100: #f3f4f6;
            --fmfi-grey-200: #e5e7eb;
            --fmfi-grey-500: #6b7280;
            --fmfi-grey-800: #1f2937;
        }}

        .stApp {{
            background: linear-gradient(180deg, #ffffff 0%, #f7f7f8 100%);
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
        }}

        .brand-logo {{
            width: 1.15rem;
            height: 1.15rem;
            object-fit: contain;
            display: block;
        }}

        .hero-title {{
            text-align: center;
            font-size: clamp(2rem, 4vw, 3.1rem);
            font-weight: 720;
            letter-spacing: 0;
            margin-bottom: 1rem;
            color: #111827;
        }}

        .hero-subtitle {{
            color: var(--fmfi-grey-500);
            max-width: 44rem;
            margin: 0 0 2.4rem;
            line-height: 1.65;
            text-align: center;
        }}

        .hero-subtitle-wrap {{
            display: flex;
            justify-content: center;
        }}

        .info-card {{
            border: 1px solid var(--fmfi-grey-200);
            border-left: 5px solid var(--fmfi-red);
            border-radius: 14px;
            background: #ffffff;
            padding: 1.25rem 1.35rem;
            box-shadow: 0 12px 35px rgba(17, 24, 39, 0.06);
            margin-bottom: 1rem;
        }}

        .section-label {{
            color: var(--fmfi-red);
            font-weight: 700;
            font-size: 0.82rem;
            text-transform: uppercase;
            margin-bottom: 0.55rem;
        }}

        .program-group-title {{
            margin: 1rem 0 0.45rem;
            font-size: 1rem;
            font-weight: 700;
            color: #111827;
        }}

        .meta-line {{
            margin-bottom: 0.85rem;
            color: var(--fmfi-grey-800);
        }}

        .muted {{
            color: var(--fmfi-grey-500);
        }}

        .footer-note {{
            text-align: center;
            margin-top: 2.4rem;
            color: var(--fmfi-grey-500);
            font-size: 0.8rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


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


def render_info_card(label: str, body: str) -> None:
    st.markdown(
        f"""
        <section class="info-card">
            <div class="section-label">{label}</div>
            <div>{body}</div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_program_links(programs: list[tuple[str, str, str]]) -> str:
    return "".join(
        f'<li><a href="{href}" target="_blank" rel="noopener noreferrer">{name}</a> '
        f'<span class="muted">({code})</span></li>'
        for name, code, href in programs
    )


def main() -> None:
    st.set_page_config(
        page_title="O projekte",
        page_icon="CA",
        layout="wide",
    )
    apply_theme()
    render_brand()

    indexed_course_count = get_indexed_course_count()
    courses_last_updated = get_courses_last_updated_label()
    best_retrieval_eval = get_best_retrieval_eval_row()
    answer_eval_summary = get_answer_eval_summary()

    st.markdown('<h1 class="hero-title">O projekte</h1>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-subtitle-wrap">
            <p class="hero-subtitle">
                Vyhľadávanie univerzitných predmetov prirodzeným jazykom.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_info_card(
        "Autor a dátum",
        """
        <p><strong>Autor:</strong> Tomáš Belák</p>
        <p><strong>Vytvorené:</strong> 2026</p>
        """,
    )

    render_info_card(
        "Technický popis",
        f"""
        <p>
            Ide o RAG systém nad predmetovými listami. Používa hybridné
            vyhľadávanie ako kombináciu BM25 a vector searchu. Projekt zahŕňa
            aj možnosť LLM query rewriteu prispôsobeného na typ vyhľadávania
            a LLM rerank. Nad vybranými predmetmi ponúka aj answer generation
            vrstvu.
        </p>
        <p class="muted">
            Použité technológie: Python, Streamlit, FastAPI, ChromaDB,
            LangChain, sentence-transformers, BM25, Ollama, OpenRouter,
            Pydantic, requests, BeautifulSoup a pandas.
        </p>
        <p>
            <a href="{README_URL}"
            target="_blank" rel="noopener noreferrer">README.md</a>
        </p>
        """,
    )

    render_info_card(
        "Evaluácia",
        f"""
        <p>
            Retrieval pipeline bola vyhodnotená na datasete 30 queries.
            Najlepšia konfigurácia bola
            <strong>{best_retrieval_eval["configuration"]}</strong>.
        </p>
        <p class="muted">
            Recall@5: {float(best_retrieval_eval["avg_recall_at_5"]):.3f} ·
            Precision@5: {float(best_retrieval_eval["avg_precision_at_5"]):.3f} ·
            MRR: {float(best_retrieval_eval["mrr"]):.3f} ·
            HitRate@5: {float(best_retrieval_eval["hit_rate_at_5"]):.3f}
        </p>
        <p>
            Answer generation bola následne manuálne hodnotená na vzorke 10 queries.
        </p>
        <p class="muted">
            Groundedness: {answer_eval_summary["groundedness"]:.1f}/2 ·
            Correctness: {answer_eval_summary["correctness"]:.1f}/2 ·
            Coverage: {answer_eval_summary["coverage"]:.1f}/2 ·
            Clarity: {answer_eval_summary["clarity"]:.1f}/2
        </p>
        """,
    )

    render_info_card(
        "Zaindexované predmety a programy",
        f"""
        <p class="meta-line"><strong>Počet zaindexovaných predmetov:</strong> {indexed_course_count}</p>
        <p class="muted">
            Aktuálny index obsahuje predmety z nasledovných študijných programov.
        </p>
        <div class="program-group-title">Bakalárske programy</div>
        <p class="muted">Momentálne nie sú v indexe zahrnuté.</p>
        <div class="program-group-title">Magisterské programy</div>
        <ul>
            {render_program_links(MAGISTER_PROGRAMS)}
        </ul>
        """,
    )

    #Čas je odvodený od aktuálneho súboru <code>data/processed/courses.jsonl</code>, z ktorého sa buduje retrieval a indexing vrstva aplikácie.
    render_info_card(
        "Aktualizácia dát",
        f"""
        <p><strong>Naposledy aktualizované dáta:</strong> {courses_last_updated}</p>
        """,
    )

    st.markdown(
        """
        <div class="footer-note">
            © 2026 Tomas Belak ·
            <a href="/" target="_self">Course Assistant</a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
