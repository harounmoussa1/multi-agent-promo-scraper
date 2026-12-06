playwright install chromium"""Interface web de l'agent.  Lancer avec :  streamlit run app.py"""
import json
import os

import pandas as pd
import streamlit as st

import config
from agent import compute_stats, run_agent

st.set_page_config(page_title="Agent de scraping IA", page_icon="🕷️", layout="wide")


def on_event(kind: str, text: str) -> None:
    """Affiche l'avancement de l'agent dans le bloc st.status en cours."""
    if kind == "tool":
        st.write(f"🔧 `{text}`")
    elif kind == "warning":
        st.warning(text)
    else:
        st.write(f"🦙 {text}")


with st.sidebar:
    mode = st.radio("Mode", ["🔎 Comparateur de prix", "🕷️ Scraper un site"])
    st.header("⚙️ Réglages")
    if not os.getenv("GROQ_API_KEY"):
        key = st.text_input("Clé API Groq", type="password",
                            help="Ou mets-la dans le fichier .env (GROQ_API_KEY=gsk_...)")
        if key:
            os.environ["GROQ_API_KEY"] = key

# =====================================================================
# Mode 1 : comparateur de prix
# =====================================================================
if mode.startswith("🔎"):
    from price_search import run_price_search, stock_level

    st.title("🔎 Comparateur de prix")
    st.caption("Entre un produit : l'agent cherche les boutiques qui le vendent, lit leurs pages "
               "et classe les offres de la moins chère à la plus chère.")
    with st.sidebar:
        if not os.getenv("SERPAPI_API_KEY"):
            serp_key = st.text_input("Clé SerpAPI (recherche Google, optionnel)", type="password",
                                     help="Ou dans .env : SERPAPI_API_KEY=... "
                                          "(100 recherches gratuites par mois sur serpapi.com)")
            if serp_key:
                os.environ["SERPAPI_API_KEY"] = serp_key
        use_google = st.checkbox("Recherche Google (SerpAPI)", value=True,
                                  disabled=not os.getenv("SERPAPI_API_KEY"),
                                  help="Résultats Google sur tout le web, en plus des moteurs gratuits. "
                                       "1 crédit SerpAPI par recherche.")
        max_sites = st.slider("Sites à visiter", 3, 25, config.PRICE_MAX_SITES)
        use_llm = st.checkbox("Utiliser le LLM pour les pages sans données structurées",
                              value=True, disabled=not os.getenv("GROQ_API_KEY"),
                              help="Sans clé Groq, seules les données JSON-LD et meta sont lues.")
        new_only = st.checkbox("Produits neufs uniquement", value=False,
                               help="Écarte les offres reconditionnées ou d'occasion.")
        use_browser = st.checkbox("Ouvrir un navigateur pour les sites en JavaScript", value=False,
                                  help="Plus complet mais beaucoup plus lent.")
        respect_robots = st.checkbox("Respecter le robots.txt", value=False,
                                     help="Décoché : les pages sont visitées sans lire le robots.txt.")
        st.info("Certaines boutiques bloquent les robots : elles apparaissent comme "
                "refusées dans la liste des pages.")

    product = st.text_input("Produit recherché", placeholder="ex : iPhone 15 128 Go, Samsung Galaxy A55, PS5 Slim")
    c1, c2 = st.columns(2)
    country = c1.selectbox("Pays (aide la recherche)", list(config.COUNTRIES),
                           format_func=lambda c: config.COUNTRIES[c]["name"])
    local = config.COUNTRIES[country]["currency"]
    currency = c2.selectbox("Monnaie d'affichage", config.CURRENCIES,
                            index=config.CURRENCIES.index(local))
    st.caption("Astuce : plus le nom est précis (modèle, capacité), plus la comparaison est juste.")

    if st.button("🔎 Chercher les meilleurs prix", type="primary", disabled=not product.strip()):
        with st.status("Recherche en cours...", expanded=True) as status:
            res = run_price_search(product, country=country, currency=currency,
                                   max_sites=max_sites, use_llm=use_llm,
                                   use_browser=use_browser, new_only=new_only,
                                   respect_robots=respect_robots, use_google=use_google,
                                   on_event=on_event)
            status.update(label="Terminé", state="error" if not res.offers else "complete",
                          expanded=False)
        st.session_state["price_result"] = res

    res = st.session_state.get("price_result")
    if res:
        for err in res.errors:
            st.error(err)
        col = f"prix ({res.currency})"
        if res.offers:
            def describe(o):
                price, cur = ((o[col], res.currency) if o[col] is not None
                              else (o["prix affiché"], o["devise"] or ""))
                return f"**{price:,.2f} {cur}** chez **{o['site']}** — [{o['name']}]({o['url']})"

            # Les offres sont triées : en stock d'abord, puis par prix
            best = res.offers[0]
            in_stock = stock_level(best.get("disponibilité")) == 0
            st.success(f"🏆 {'Meilleur prix en stock' if in_stock else 'Meilleur prix'} : "
                       + describe(best))
            cheapest = min((o for o in res.offers if o[col] is not None),
                           key=lambda o: o[col], default=best)
            if cheapest is not best and cheapest[col] is not None and best[col] is not None \
                    and cheapest[col] < best[col]:
                st.info("💡 Moins cher, mais disponibilité non confirmée : " + describe(cheapest))
            priced = [o[col] for o in res.offers if o[col] is not None]
            if len(priced) > 1:
                m1, m2, m3 = st.columns(3)
                m1.metric(f"Moins cher ({res.currency})", f"{min(priced):,.2f}")
                m2.metric(f"Plus cher ({res.currency})", f"{max(priced):,.2f}")
                m3.metric(f"Économie possible ({res.currency})", f"{max(priced) - min(priced):,.2f}")
            df = pd.DataFrame(res.offers)
            st.dataframe(df, use_container_width=True, hide_index=True, column_config={
                "url": st.column_config.LinkColumn("lien"),
                col: st.column_config.NumberColumn(col, format="%.2f"),
            })
            d1, d2 = st.columns(2)
            d1.download_button("⬇️ Télécharger CSV", df.to_csv(index=False).encode("utf-8-sig"),
                               "prix.csv", "text/csv")
            d2.download_button("⬇️ Télécharger JSON",
                               json.dumps(res.offers, ensure_ascii=False, indent=2),
                               "prix.json", "application/json")
            st.caption("Les prix sont convertis avec les taux du jour (open.er-api.com) : "
                       "vérifie le prix final (livraison, taxes) sur le site.")
        with st.expander(f"Pages visitées ({len(res.pages)})"):
            for url, page_status in res.pages:
                st.write(f"{page_status} — {url}")
    st.stop()

# =====================================================================
# Mode 2 : scraper un site (agent d'origine)
# =====================================================================
st.title("🕷️ Agent IA de scraping e-commerce")
st.caption(f"Le modèle {config.MODEL} (via Groq) lit les pages, extrait les produits "
           "et suit la pagination tout seul.")

with st.sidebar:
    site_label = st.selectbox("Site d'exemple", list(config.EXAMPLE_SITES.keys()))
    whole_site = st.toggle("🌐 Scraper tout le site", help=(
        "Donne l'URL d'accueil : l'agent trouve les catégories (sitemap ou menus), apprend "
        "la structure des pages et récupère tous les produits. Si l'exécution s'arrête "
        "(quota, limite de pages), relancer avec la même URL et la même consigne la reprend."))
    if whole_site:
        max_pages = st.slider("Pages maximum", 10, 500, config.SITE_MAX_PAGES, step=10)
        resume = st.checkbox("Reprendre l'exécution précédente si elle n'est pas finie", value=True)
    else:
        max_pages = st.slider("Pages maximum", 1, 20, 5)
        engine = st.radio("Moteur", ["Agent ReAct (agent.py)", "Pipeline LangGraph (graph.py)"],
                          help="ReAct : le LLM décide de tout. LangGraph : le code pilote, "
                               "le LLM extrait seulement.")
    st.info("Utilise uniquement des sites dont les conditions autorisent le scraping. "
            "L'agent respecte le robots.txt et fait une pause entre les requêtes.")

# ---------- Consigne ----------
start_url = st.text_input("URL de départ", config.EXAMPLE_SITES[site_label])
task = st.text_area(
    "Consigne pour l'agent",
    "Récupère tous les produits de cette catégorie (nom, prix, note, nombre d'avis, "
    "description, URL) en suivant la pagination.",
    height=100,
)
examples = st.expander("💡 Idées de consignes")
examples.markdown(
    "- *Va dans la catégorie Laptops et récupère tous les produits.*\n"
    "- *Trouve les 5 tablettes les moins chères.*\n"
    "- *Récupère les produits de toutes les sous-catégories de Computers et Phones.*\n"
    "- *Liste les livres notés 5 étoiles de la première page.*"
)

if st.button("🚀 Lancer l'agent", type="primary", disabled=not os.getenv("GROQ_API_KEY")):
    with st.status("L'agent travaille...", expanded=True) as status:
        if whole_site:
            from site_graph import run_site
            result = run_site(task=task, start_url=start_url, max_pages=max_pages,
                              on_event=on_event, resume=resume)
        else:
            if engine.startswith("Pipeline"):
                from graph import run_graph as run
            else:
                run = run_agent
            result = run(task=task, start_url=start_url, max_pages=max_pages, on_event=on_event)
        status.update(label="Terminé", state="error" if result.errors else "complete",
                      expanded=False)
    st.session_state["result"] = result

# ---------- Résultats ----------
result = st.session_state.get("result")
if result:
    for err in result.errors:
        st.error(err)
    st.subheader(f"📦 {len(result.products)} produits · {len(result.pages_visited)} pages visitées")
    if result.summary:
        st.markdown(result.summary)
    s = compute_stats(result.products)
    lines = []
    if "min_price" in s:
        cur = s["currency"]
        lines += [f"💰 **Moins cher :** {s['min_price'][1]} ({s['min_price'][0]} {cur})",
                  f"💎 **Plus cher :** {s['max_price'][1]} ({s['max_price'][0]} {cur})",
                  f"📈 **Prix moyen :** {s['avg_price']} {cur}"]
    if "best_rated" in s:
        name, rating, reviews = s["best_rated"]
        lines.append(f"⭐ **Mieux noté :** {name} ({rating}/5, {reviews} avis)")
    if lines:
        st.markdown("  \n".join(lines))
    if result.products:
        df = pd.DataFrame(result.products)
        st.dataframe(df, use_container_width=True, hide_index=True,
                     column_config={"url": st.column_config.LinkColumn("url")})
        c1, c2 = st.columns(2)
        c1.download_button("⬇️ Télécharger CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           "produits.csv", "text/csv")
        c2.download_button("⬇️ Télécharger JSON",
                           json.dumps(result.products, ensure_ascii=False, indent=2),
                           "produits.json", "application/json")
    with st.expander("Pages visitées"):
        for url in result.pages_visited:
            st.write(url)
