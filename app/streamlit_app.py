"""Interface web du système multi-agent.  Lancer depuis la racine du projet (venv activé) :
    streamlit run app/streamlit_app.py
"""
import html
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # racine du projet

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from core import config  # noqa: E402

st.set_page_config(page_title="ScrapAgent · Multi-agent", page_icon="🤖", layout="wide")

# Les 4 agents : nom (tel qu'il signe ses messages), icône, rôle, modèle, couleur
AGENTS = [
    ("Orchestrateur", "🧠", "Planifie, délègue et juge le bilan", config.LIGHT_MODEL, "#A78BFA"),
    ("Navigateur", "🧭", "Choisit les pages et les boutiques", config.MODEL, "#22D3EE"),
    ("Extracteur", "🔍", "JSON-LD → CSS → LLM, au moins cher", config.MODEL, "#FBBF24"),
    ("Contrôleur qualité", "✅", "Vérifie, fait corriger, rédige", config.LIGHT_MODEL, "#34D399"),
]
COLORS = {name: color for name, _, _, _, color in AGENTS}
EXAMPLES = [
    ("🛍️ Scraper une boutique", "Récupère tous les laptops avec leur prix et leur note",
     "https://webscraper.io/test-sites/e-commerce/static/computers/laptops"),
    ("💸 Comparer des prix", "Où acheter une PS5 Slim le moins cher en France ?", ""),
]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stTextInput, .stTextArea, .stSelectbox { font-family: 'Inter', sans-serif; }
.stApp {
  background:
    radial-gradient(900px 500px at 0% -10%, rgba(139,92,246,.18), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(34,211,238,.12), transparent 60%),
    #0A0E1A;
}
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1200px; }
section[data-testid="stSidebar"] { background: #0D1324; border-right: 1px solid rgba(255,255,255,.06); }

.hero h1 {
  font-family: 'Space Grotesk', sans-serif; font-size: 2.6rem; font-weight: 700; margin: 0 0 .3rem 0;
  background: linear-gradient(90deg, #C4B5FD 0%, #8B5CF6 40%, #22D3EE 100%);
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero p { color: #9AA3B8; font-size: 1.05rem; margin: 0 0 1.4rem 0; }
.badge {
  display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-size: .78rem; font-weight: 500;
  color: #C4B5FD; background: rgba(139,92,246,.12); border: 1px solid rgba(139,92,246,.35); margin-bottom: .8rem;
}

.agents { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 1.6rem; }
@media (max-width: 900px) { .agents { grid-template-columns: repeat(2, 1fr); } }
.agent {
  position: relative; padding: 16px 16px 14px; border-radius: 16px;
  background: rgba(19,26,44,.75); border: 1px solid rgba(255,255,255,.07);
  transition: all .25s ease; overflow: hidden;
}
.agent::before { content: ""; position: absolute; inset: 0 0 auto 0; height: 3px; background: var(--c); opacity: .8; }
.agent .ico { font-size: 1.5rem; }
.agent .name { font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.05rem; color: #F1F3F9; margin-top: 4px; }
.agent .role { color: #9AA3B8; font-size: .85rem; margin-top: 2px; min-height: 2.4em; }
.agent .meta { display: flex; justify-content: space-between; margin-top: 10px; font-size: .75rem; color: #6B7390; }
.agent .meta b { color: var(--c); font-weight: 600; }
.agent.active { border-color: var(--c); box-shadow: 0 0 0 1px var(--c), 0 0 28px -6px var(--c); transform: translateY(-2px); }
.agent.active .ico { animation: pulse 1.2s ease-in-out infinite; }
@keyframes pulse { 50% { transform: scale(1.15); } }

div[data-testid="stTextArea"] textarea, div[data-testid="stTextInput"] input {
  background: #0F1526 !important; border-radius: 12px !important;
}
.stButton button, .stDownloadButton button { border-radius: 12px; font-weight: 600; }
.stButton button[kind="primary"], button[data-testid="stBaseButton-primary"] {
  background: linear-gradient(90deg, #8B5CF6, #6366F1 55%, #22D3EE); border: 0; color: white;
  box-shadow: 0 8px 24px -8px rgba(139,92,246,.7); padding: .6rem 1.4rem;
}
.stButton button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover { filter: brightness(1.1); }

.feed-title { font-family: 'Space Grotesk', sans-serif; font-weight: 700; color: #F1F3F9; margin: .4rem 0 .6rem; }
.msg {
  border-left: 3px solid var(--c); background: rgba(19,26,44,.8); border-radius: 0 12px 12px 0;
  padding: 9px 14px; margin: 6px 0; font-size: .92rem; color: #D7DBE7;
}
.msg .who { font-weight: 600; color: var(--c); font-size: .82rem; margin-bottom: 2px; }
.msg .who span { color: #6B7390; font-weight: 500; }
.log { font-family: ui-monospace, Consolas, monospace; font-size: .78rem; color: #6B7390; margin: 3px 0 3px 4px; }
.warn { font-size: .82rem; color: #FBBF24; margin: 4px 0 4px 4px; white-space: pre-wrap; }

.report {
  position: relative; padding: 20px 22px; border-radius: 18px; margin: 1rem 0 1.2rem;
  background: linear-gradient(#131A2C, #131A2C) padding-box,
              linear-gradient(90deg, #8B5CF6, #22D3EE) border-box;
  border: 1px solid transparent; color: #E6E9F2; line-height: 1.65;
}
.report .label { font-size: .75rem; letter-spacing: .08em; text-transform: uppercase; color: #A78BFA; font-weight: 600; margin-bottom: 6px; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 1.2rem; }
.kpi { padding: 14px 16px; border-radius: 14px; background: rgba(19,26,44,.8); border: 1px solid rgba(255,255,255,.07); }
.kpi .v { font-family: 'Space Grotesk', sans-serif; font-size: 1.7rem; font-weight: 700; color: #F1F3F9; }
.kpi .l { font-size: .8rem; color: #9AA3B8; }
.best {
  padding: 18px 22px; border-radius: 18px; margin-bottom: 1.2rem;
  background: linear-gradient(120deg, rgba(52,211,153,.16), rgba(34,211,238,.10));
  border: 1px solid rgba(52,211,153,.45);
}
.best .l { font-size: .8rem; color: #A7F3D0; font-weight: 600; }
.best .p { font-family: 'Space Grotesk', sans-serif; font-size: 2rem; font-weight: 700; color: #6EE7B7; }
.best a { color: #A5F3FC; }
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid rgba(255,255,255,.07); }
button[data-baseweb="tab"] { font-weight: 600; }
</style>
""", unsafe_allow_html=True)


def agent_cards(active: str | None = None, counts: dict | None = None) -> str:
    counts = counts or {}
    cards = []
    for name, icon, role, model, color in AGENTS:
        cls = "agent active" if name == active else "agent"
        n = counts.get(name, 0)
        cards.append(
            f'<div class="{cls}" style="--c:{color}"><div class="ico">{icon}</div>'
            f'<div class="name">{name}</div><div class="role">{role}</div>'
            f'<div class="meta"><span>{model.split("/")[-1]}</span><b>{n} msg</b></div></div>')
    return '<div class="agents">' + "".join(cards) + "</div>"


def bubble(sender: str, to: str, content: str) -> str:
    color = COLORS.get(sender, "#8B5CF6")
    return (f'<div class="msg" style="--c:{color}"><div class="who">{html.escape(sender)} '
            f'<span>→ {html.escape(to)}</span></div>{html.escape(content)}</div>')


def parse_agent_message(text: str) -> tuple[str, str, str] | None:
    """« 🧠 Orchestrateur → Navigateur : ... » -> (expéditeur, destinataire, contenu)."""
    for name, icon, *_ in AGENTS:
        prefix = f"{icon} {name} → "
        if text.startswith(prefix):
            to, _, content = text[len(prefix):].partition(" : ")
            return name, to, content
    return None


# ---------- barre latérale ----------
with st.sidebar:
    st.markdown("### ⚙️ Réglages")
    if not os.getenv("GROQ_API_KEY"):
        key = st.text_input("Clé API Groq", type="password",
                            help="Ou mets-la dans le fichier .env (GROQ_API_KEY=gsk_...)")
        if key:
            os.environ["GROQ_API_KEY"] = key
    max_pages = st.slider("Pages maximum (scraping)", 1, 50, 5)
    max_sites = st.slider("Boutiques maximum (comparaison)", 3, 20, config.PRICE_MAX_SITES)
    new_only = st.toggle("Produits neufs uniquement", value=False)
    use_browser = st.toggle("Navigateur pour les sites en JavaScript", value=False,
                            help="Plus complet mais beaucoup plus lent.")
    st.divider()
    st.caption("Les prix et les produits sont toujours vérifiés par le code contre la page "
               "(garde-fou anti-hallucination). Robots.txt et pause entre les requêtes respectés "
               "en mode scraping.")

# ---------- en-tête ----------
st.markdown("""
<div class="hero">
  <span class="badge">LangGraph · Groq · 4 agents</span>
  <h1>ScrapAgent</h1>
  <p>Décris ce que tu veux en une phrase : les agents planifient, explorent, extraient et vérifient pour toi.</p>
</div>
""", unsafe_allow_html=True)
cards = st.empty()
cards.markdown(agent_cards(), unsafe_allow_html=True)

# ---------- demande ----------
def use_example(request: str, url: str) -> None:
    st.session_state["request"] = request
    st.session_state["url"] = url


with st.container(border=True):
    ex = st.columns(len(EXAMPLES) + 2)
    for col, (label, request, url) in zip(ex, EXAMPLES):
        col.button(label, on_click=use_example, args=(request, url), width="stretch")
    request = st.text_area("Ta demande", key="request", height=90, placeholder=(
        "ex : « Récupère tous les laptops avec leur prix et leur note » (avec une URL)\n"
        "ou : « Où acheter une PS5 Slim le moins cher en France ? »"))
    c1, c2, c3 = st.columns([2, 1.3, 1])
    url = c1.text_input("URL du site (seulement pour scraper un site)", key="url",
                        placeholder="https://...")
    country = c2.selectbox("Pays", list(config.COUNTRIES), format_func=lambda c: config.COUNTRIES[c]["name"],
                           help="« Tous les pays » : l'Orchestrateur le déduit de la demande.")
    currency_choice = c3.selectbox("Monnaie", ["Auto"] + config.CURRENCIES)
    launch = st.button("🚀 Lancer les agents", type="primary",
                       disabled=not request.strip() or not os.getenv("GROQ_API_KEY"))

# ---------- exécution en direct ----------
if launch:
    from graph.multi_agent_graph import run_multi_agent

    counts: dict[str, int] = {}
    st.markdown('<div class="feed-title">💬 Les agents travaillent…</div>', unsafe_allow_html=True)
    feed = st.container(height=420, border=True)

    def on_event(kind: str, text: str) -> None:
        if kind == "agent" and (parsed := parse_agent_message(text)):
            sender, to, content = parsed
            counts[sender] = counts.get(sender, 0) + 1
            cards.markdown(agent_cards(active=sender, counts=counts), unsafe_allow_html=True)
            feed.markdown(bubble(sender, to, content), unsafe_allow_html=True)
        elif kind == "warning":
            feed.markdown(f'<div class="warn">⚠ {html.escape(text)}</div>', unsafe_allow_html=True)
        else:
            feed.markdown(f'<div class="log">› {html.escape(text)}</div>', unsafe_allow_html=True)

    with st.spinner("Mission en cours…"):
        res = run_multi_agent(request, url=url, country=country,
                              currency=None if currency_choice == "Auto" else currency_choice,
                              max_pages=max_pages, max_sites=max_sites, use_browser=use_browser,
                              new_only=new_only, on_event=on_event)
    cards.markdown(agent_cards(counts=counts), unsafe_allow_html=True)
    st.session_state["multi_result"] = res
    st.rerun()  # affiche les résultats proprement (le fil en direct disparaît)

# ---------- résultats ----------
res = st.session_state.get("multi_result")
if res:
    counts = {}
    for m in res.messages:
        counts[m["from"]] = counts.get(m["from"], 0) + 1
    cards.markdown(agent_cards(counts=counts), unsafe_allow_html=True)

    if res.report:
        st.markdown(f'<div class="report"><div class="label">📝 Rapport du Contrôleur qualité</div>'
                    f'{html.escape(res.report)}</div>', unsafe_allow_html=True)

    calls = res.stats.get("appels_llm", {})
    methods = res.stats.get("par_methode", {}) or {}
    main_method = max(methods, key=methods.get).upper() if methods else "—"
    kpis = [(len(res.items), "résultats validés"), (len(res.pages_visited), "pages visitées"),
            (sum(calls.values()), "appels au LLM"), (main_method, "méthode principale")]
    st.markdown('<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="v">{v}</div><div class="l">{label}</div></div>' for v, label in kpis)
        + "</div>", unsafe_allow_html=True)

    if res.mission == "compare" and res.items:
        best, col = res.items[0], f"prix ({res.currency})"
        if best.get(col) is not None:
            st.markdown(
                f'<div class="best"><div class="l">🏆 Meilleure offre</div>'
                f'<div class="p">{best[col]:,.2f} {html.escape(res.currency)}</div>'
                f'chez <b>{html.escape(best["site"])}</b> — '
                f'<a href="{html.escape(best["url"])}" target="_blank">{html.escape(best["name"])}</a></div>',
                unsafe_allow_html=True)

    tab_names = ["📦 Résultats", f"💬 Dialogue des agents ({len(res.messages)})",
                 f"🌐 Pages visitées ({len(res.pages_visited)})"]
    if res.errors:
        tab_names.append(f"⚠️ Alertes ({len(res.errors)})")
    tabs = st.tabs(tab_names)

    with tabs[0]:
        if res.items:
            df = pd.DataFrame(res.items)
            column_config = {"url": st.column_config.LinkColumn("lien")}
            if res.mission == "compare":
                col = f"prix ({res.currency})"
                column_config[col] = st.column_config.NumberColumn(col, format="%.2f")
            else:
                column_config.update({
                    "name": "produit", "currency": "devise", "reviews_count": "avis",
                    "category": "catégorie", "availability": "disponibilité",
                    "price": st.column_config.NumberColumn("prix", format="%.2f"),
                    "rating": st.column_config.NumberColumn("note", format="%.1f ⭐")})
            st.dataframe(df, width="stretch", hide_index=True, column_config=column_config)
            d1, d2, _ = st.columns([1, 1, 3])
            d1.download_button("⬇️ CSV", df.to_csv(index=False).encode("utf-8-sig"),
                               "resultats.csv", "text/csv", width="stretch")
            d2.download_button("⬇️ JSON", json.dumps(res.items, ensure_ascii=False, indent=2),
                               "resultats.json", "application/json", width="stretch")
        else:
            st.info("Aucun résultat validé pour cette mission.")
    with tabs[1]:
        st.markdown("".join(bubble(m["from"], m["to"], m["content"]) for m in res.messages),
                    unsafe_allow_html=True)
    with tabs[2]:
        for page_url in res.pages_visited:
            st.markdown(f"- [{page_url}]({page_url})")
    if res.errors:
        with tabs[3]:
            for err in res.errors:
                st.warning(err)
