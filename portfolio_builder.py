"""portfolio_builder.py : recherche d'actifs, édition de l'allocation et ajout d'un actif (Streamlit)."""
import html
import re
import threading
from concurrent.futures import ThreadPoolExecutor

import requests
import streamlit as st
import yfinance as yf

_AC = {"EQUITY": "Equity", "ETF": "ETF", "MUTUALFUND": "Fund", "BOND": "Bond", "CRYPTOCURRENCY": "Crypto"}
_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"}
_AC_OPTS = ["Equity", "ETF", "Fund", "Bond", "Crypto", "Autre"]
_CCY_OPTS = ["EUR", "USD", "CHF", "GBP", "Autre"]
_FC_OPTS = ["Auto", "Actions", "Credit & Obligations", "Immobilier", "Alternatif"]
_ISIN_RE = re.compile(r"[A-Z]{2}[A-Z0-9]{10}")
# Places testées avec « ISIN + suffixe » ("" = ISIN seul), dans l'ordre de priorité
_SUFFIXES = ("", ".F", ".DE", ".PA", ".AS", ".MI", ".MC", ".BR", ".LS", ".SW",
             ".L", ".TO", ".VI", ".CO", ".ST", ".OL")
# Code de place justETF (MIC) -> suffixe Yahoo, places en EUR d'abord
_MIC_SUFFIX = {"XETR": ".DE", "XMIL": ".MI", "XAMS": ".AS", "XPAR": ".PA", "XBRU": ".BR",
               "XSWX": ".SW", "XLON": ".L", "XSTU": ".SG"}


# ---------------------------------------------------------------- calcul
def normalize_weights(alloc: dict[str, float], total: float = 1.0) -> dict[str, float]:
    s = sum(alloc.values()) if alloc else 0
    if total <= 0 or s <= 0:
        return {}
    return {k: v / s * total for k, v in alloc.items()}


# ---------------------------------------------------------------- recherche
@st.cache_data(ttl=86400, show_spinner=False)
def _yahoo_raw(query: str, limit: int) -> list[dict]:
    """Lève en cas d'erreur : une erreur n'est donc jamais mise en cache 24 h."""
    r = requests.get("https://query1.finance.yahoo.com/v1/finance/search",
                     params={"q": query, "quotesCount": limit, "newsCount": 0},
                     headers=_UA, timeout=5)
    r.raise_for_status()
    return [{"symbol": q["symbol"].upper(),
             "name": q.get("shortname") or q.get("longname") or q["symbol"],
             "asset_class": _AC.get(q.get("quoteType")),
             "region": None, "currency": None, "isin": q.get("isin")}
            for q in r.json().get("quotes", []) if q.get("symbol")][:limit]


def search_yahoo(query: str, limit: int = 8) -> list[dict]:
    try:
        return _yahoo_raw(query, limit)
    except Exception:
        return []


# ---------------------------------------------------------------- noms d'actifs
def is_placeholder_name(name: str | None, symbol: str) -> bool:
    """Vrai si le nom est inexploitable : vide, égal au ticker ou dérivé d'un code de fonds."""
    n, s = str(name or "").strip(), symbol.strip().upper()
    if not n or n == s:  # comparaison sensible à la casse : « Meta » reste valable pour META
        return True
    code = s.split(".")[0]
    # Yahoo renvoie parfois « 0P....F,0P.... » en guise de nom de fonds
    return code.startswith("0P") and code in n.upper()


def _yf_info_name(symbol: str, timeout: float) -> str | None:
    """Nom via yfinance. .info n'a pas de délai réglable, d'où le thread à attente bornée."""
    box: list[dict] = []

    def _run() -> None:
        try:
            box.append(yf.Ticker(symbol).info or {})
        except Exception:
            pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout)
    info = box[0] if box else {}
    for key in ("longName", "shortName"):
        v = str(info.get(key) or "").strip()
        if not is_placeholder_name(v, symbol):
            return v
    return None


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_asset_name(symbol: str, timeout: int = 5) -> str | None:
    """Nom complet d'un actif (yfinance, puis recherche Yahoo). None si introuvable."""
    s = symbol.strip().upper()
    if not s:
        return None
    if name := _yf_info_name(s, timeout):
        return name
    for r in search_yahoo(s):
        # Correspondance exacte : ne jamais reprendre le nom d'un autre titre
        if r["symbol"] == s and not is_placeholder_name(r["name"], s):
            return str(r["name"]).strip()
    return None


# ---------------------------------------------------------------- repli ISIN
def _clean_isin(text: str) -> str | None:
    """ISIN normalisé (majuscules, sans espaces), ou None si le motif ne correspond pas."""
    s = "".join(str(text or "").split()).upper()
    return s if _ISIN_RE.fullmatch(s) else None


def _probe_yf(candidate: str, timeout: int = 5) -> dict | None:
    """Actif coté si au moins 5 cours sur 1 mois, sinon None. Attente bornée par un thread."""
    box: dict = {}

    def _run() -> None:
        try:
            t = yf.Ticker(candidate)  # avec un ISIN seul, yfinance le résout lui-même
            if len(t.history(period="1mo", timeout=timeout)) < 5:
                return
            box["symbol"] = t.ticker.upper()
            info = t.info or {}  # facultatif : le candidat est déjà retenu
            box["name"] = info.get("longName") or info.get("shortName")
            box["asset_class"] = _AC.get(info.get("quoteType"))
        except Exception:
            pass

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(2 * timeout)
    found = dict(box)
    return found if "symbol" in found else None


def _probe_many(candidates: list[str]) -> list[dict | None]:
    """Teste les candidats en parallèle ; les résultats gardent l'ordre d'entrée."""
    with ThreadPoolExecutor(max_workers=6) as pool:
        return list(pool.map(_probe_yf, candidates))


def _justetf_listings(isin: str, timeout: int = 5) -> tuple[str | None, list[str]]:
    """Nom et tickers au format Yahoo lus sur la fiche justETF. Lève en cas d'erreur réseau."""
    r = requests.get("https://www.justetf.com/en/etf-profile.html",
                     params={"isin": isin}, headers=_UA, timeout=timeout)
    r.raise_for_status()

    def _text(fragment: str) -> str:
        return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", fragment)).split())

    title = re.search(r"<h1[^>]*>(.*?)</h1>", r.text, re.DOTALL)
    found: dict[str, list[str]] = {}
    # Cellules repérées par data-testid="etf-trade-data-panel_row-<mic>_ticker"
    cells = re.finditer(r'data-testid="etf-trade-data-panel_row-([a-z]+)_ticker"[^>]*>'
                        r"(.*?)</(?:td|span|div|a)>", r.text, re.DOTALL | re.IGNORECASE)
    for m in cells:
        mic, ticker = m.group(1).upper(), _text(m.group(2)).upper()
        if mic in _MIC_SUFFIX and re.fullmatch(r"[A-Z0-9]{1,12}", ticker):
            found.setdefault(mic, []).append(ticker + _MIC_SUFFIX[mic])
    symbols = [s for mic in _MIC_SUFFIX for s in found.get(mic, [])]
    return (_text(title.group(1)) or None) if title else None, list(dict.fromkeys(symbols))


@st.cache_data(ttl=86400, show_spinner=False)
def lookup_by_isin(isin: str, limit: int = 5) -> list[dict]:
    """Résout un ISIN : recherche Yahoo, puis yfinance par place, puis justETF."""
    code = _clean_isin(isin)
    if not code:
        return []

    def _row(symbol: str, name: str | None, asset_class: str | None) -> dict:
        return {"symbol": symbol, "name": name or symbol, "asset_class": asset_class,
                "region": None, "currency": None, "isin": code}

    # a. API de recherche Yahoo
    try:
        if hits := _yahoo_raw(code, limit):
            return [{**h, "isin": code} for h in hits]
    except Exception:
        pass

    # b. yfinance : ISIN seul, puis ISIN + suffixe de place
    out: dict[str, dict] = {}
    for hit in _probe_many([code + sfx for sfx in _SUFFIXES]):
        if hit:
            out.setdefault(hit["symbol"], _row(hit["symbol"], hit.get("name"),
                                               hit.get("asset_class")))
    if out:
        return list(out.values())[:limit]

    # c. justETF : la fiche donne le ticker de chaque place (ETF, ETC, ETN)
    try:
        name, symbols = _justetf_listings(code)
    except Exception:
        return []
    quoted = [s for s, hit in zip(symbols, _probe_many(symbols), strict=True) if hit]
    # Si Yahoo ne confirme aucun cours (panne, quota), on propose quand même les tickers :
    # check_symbol les revalidera au moment de l'ajout.
    return [_row(s, name, "ETF") for s in (quoted or symbols)[:limit]]


def combine_search(store, query: str, limit: int = 12) -> list[dict]:
    out, seen = [], set()
    for r in store.search_local(query) + search_yahoo(query):
        s = r["symbol"].upper()
        if s not in seen:
            seen.add(s)
            out.append(r)
    return out[:limit]


# ---------------------------------------------------------------- éditeur d'allocation
def init_alloc_state(default_alloc: dict[str, float], names: dict[str, str]) -> None:
    st.session_state.setdefault("alloc", dict(default_alloc))
    st.session_state.setdefault("alloc_names", dict(names))


def _purge_sliders() -> None:
    for k in [k for k in st.session_state if k.startswith("w_")]:
        del st.session_state[k]


def sync_alloc() -> None:
    """Recopie les valeurs des champs de saisie (w_*) dans st.session_state['alloc']."""
    a = st.session_state["alloc"]
    for s in a:
        if (k := f"w_{s}") in st.session_state:
            a[s] = float(st.session_state[k])


def _normalize() -> None:
    sync_alloc()
    n = normalize_weights(st.session_state["alloc"], 100.0)
    if n:
        a = {s: round(v, 2) for s, v in n.items()}
        # Résidu d'arrondi reporté sur la plus grosse ligne : total à 100,00 exactement
        top = max(a, key=a.get)
        a[top] = round(a[top] + 100.0 - sum(a.values()), 2)
        st.session_state["alloc"] = a
        for s, v in st.session_state["alloc"].items():
            st.session_state[f"w_{s}"] = v


def _delete(s: str) -> None:
    st.session_state["alloc"].pop(s, None)
    st.session_state.pop(f"w_{s}", None)


def _clear(step: str) -> None:
    if step == "ask":
        st.session_state["confirm_clear"] = True
    elif step == "ok":
        _purge_sliders()
        st.session_state["alloc"] = {}
        st.session_state["confirm_clear"] = False
    else:
        st.session_state["confirm_clear"] = False


def _gauge(tot: float) -> None:
    """Jauge Investi / Liquidités (CSS .alloc-gauge défini dans l'app) ; rouge si > 100 %."""
    inv, cash = min(tot, 100.0), max(0.0, 100.0 - tot)
    col = "#2E6DA4" if tot <= 100.0001 else "#B23A48"
    st.markdown(f'<div class="alloc-gauge"><div style="width:{inv:.1f}%;background:{col}"></div>'
                f'<div style="width:{cash:.1f}%"></div></div>', unsafe_allow_html=True)


def _toggle_fc_editor(s: str, current: str) -> None:
    """Ouvre ou ferme le sélecteur de catégorie d'une ligne."""
    if st.session_state.get("edit_fc") == s:
        st.session_state["edit_fc"] = None
    else:
        st.session_state["edit_fc"] = s
        st.session_state[f"fc_{s}"] = current


def _on_fc_change(store, s: str, meta: dict) -> None:
    choice = st.session_state[f"fc_{s}"]
    # "" et non None : upsert_asset conserve l'ancienne valeur quand on lui passe None.
    # region, sector et currency sont repris pour les lignes historiques absentes de la base.
    store.upsert_asset(s, meta["name"], asset_class="Fund", region=meta.get("region"),
                       sector=meta.get("sector"), currency=meta.get("ccy"),
                       factsheet_class="" if choice == "Auto" else choice)
    st.session_state["edit_fc"] = None


def render_alloc_editor(meta_fn, store=None) -> dict[str, float]:
    sync_alloc()
    alloc = st.session_state["alloc"]
    names = st.session_state.get("alloc_names", {})
    tot = sum(alloc.values())
    m1, m2 = st.columns(2)
    ecart = round(tot - 100, 2) + 0.0  # + 0.0 évite l'affichage « -0.00 »
    m1.metric("Investi", f"{tot:.2f} %", delta=f"{ecart:+.2f} % vs 100 %", delta_color="off")
    m2.metric("Liquidités", f"{max(0.0, 100 - tot):.2f} %")
    _gauge(tot)
    st.caption("Utilisez le point comme séparateur décimal (ex. 0.94). "
               "La virgule n'est pas acceptée par Streamlit.")

    b1, b2 = st.columns(2)
    b1.button("Normaliser à 100 %", on_click=_normalize, disabled=tot <= 0, use_container_width=True)
    if st.session_state.get("confirm_clear"):
        c1, c2 = b2.columns(2)
        c1.button("Confirmer", on_click=_clear, args=("ok",), type="primary", use_container_width=True)
        c2.button("Annuler", on_click=_clear, args=("no",), use_container_width=True)
    else:
        b2.button("Vider", on_click=_clear, args=("ask",), disabled=not alloc, use_container_width=True)

    with st.container(height=470, border=False):
        stored = store.all_assets() if store is not None else {}
        for s, w in sorted(alloc.items(), key=lambda kv: -kv[1]):
            k = f"w_{s}"
            st.session_state.setdefault(k, float(w))
            meta = meta_fn(s) or {}
            name = meta.get("name") or names.get(s) or s
            c = st.columns([6, 3, 1, 1], vertical_alignment="center")
            c[0].markdown(f"**{name}**  \n`{s}`")
            alloc[s] = float(c[1].number_input("w", min_value=0.0, max_value=100.0, step=0.01,
                                               format="%.2f", key=k, label_visibility="collapsed"))
            is_fund = store is not None and meta.get("kind") == "Fonds"
            if is_fund:
                current = stored.get(s, {}).get("factsheet_class") or "Auto"
                c[2].button("✏️", key=f"edit_{s}", on_click=_toggle_fc_editor, args=(s, current),
                            help=f"Catégorie factsheet : {meta.get('cls')}")
            c[3].button("🗑", key=f"del_{s}", on_click=_delete, args=(s,))
            if is_fund and st.session_state.get("edit_fc") == s:
                st.selectbox(f"Catégorie factsheet (actuelle : {meta.get('cls')})", _FC_OPTS,
                             key=f"fc_{s}", on_change=_on_fc_change,
                             args=(store, s, {**meta, "name": name}))
    return dict(alloc)


# ---------------------------------------------------------------- ajout d'un actif
def _add(store, chk, symbol, name, **kw):
    s = symbol.strip().upper()
    if not s:
        return "error", "Ticker requis."
    if s in st.session_state["alloc"]:
        return "warning", f"{s} est déjà dans le portefeuille."
    ok, why = chk(s)
    if not ok:
        return "error", f"{s} : {why}"
    name = (name or "").strip()
    if is_placeholder_name(name, s):
        with st.spinner("Récupération du nom…"):
            name = fetch_asset_name(s) or s
    store.upsert_asset(s, name, **kw)
    st.session_state["alloc"][s] = 5.0
    st.session_state.setdefault("alloc_names", {})[s] = name
    st.session_state[f"w_{s}"] = 5.0
    return "success", f"{s} ajouté au portefeuille."


def _fc_value(key: str) -> str | None:
    """Catégorie choisie, ou None pour « Auto » (ou champ non affiché)."""
    v = st.session_state.get(key)
    return None if v in (None, "Auto") else v


def _on_search_add(store, chk):
    res, i = st.session_state.get("search_results", []), st.session_state.get("sel")
    if i is None or not 0 <= i < len(res):
        return
    r = res[i]
    lvl, msg = _add(store, chk, r["symbol"], r["name"], asset_class=r.get("asset_class"),
                    region=r.get("region"), currency=r.get("currency"), isin=r.get("isin"),
                    factsheet_class=_fc_value(f"s_fc_{r['symbol']}"))
    st.session_state["_flash"] = (lvl, msg)
    if lvl == "success":
        st.session_state["q"] = ""
        st.session_state["search_results"] = []
        st.session_state.pop("sel", None)


def _on_manual_add(store, chk):
    g = st.session_state.get
    lvl, msg = _add(store, chk, g("m_t", ""), g("m_n", ""),
                    asset_class=None if g("m_c") == "Autre" else g("m_c"),
                    currency=None if g("m_d") == "Autre" else g("m_d"),
                    sector=(g("m_s", "").strip() or None),
                    isin=(g("m_i", "").strip().upper() or None),
                    factsheet_class=_fc_value("m_fc"))
    st.session_state["_flash"] = (lvl, msg)
    if lvl == "success":
        st.session_state.update(m_t="", m_n="", m_c="Equity", m_d="EUR", m_s="", m_i="", m_fc="Auto")


def add_asset_ui(store, check_symbol) -> None:
    lvl, msg = st.session_state.pop("_flash", (None, None))
    if lvl:
        getattr(st, lvl)(msg)

    t_search, t_manual = st.tabs(["🔎 Recherche", "✍️ Ajout manuel"])

    with t_search:
        q = st.text_input("Rechercher un actif (nom, ticker, ISIN)", key="q").strip()
        isin = _clean_isin(q)
        if len(q) < 2:
            st.caption("Saisir au moins 2 caractères.")
            st.session_state["search_results"] = []
        else:
            found = combine_search(store, q)
            if not found and isin:
                with st.spinner("Recherche de l'ISIN sur d'autres sources…"):
                    found = lookup_by_isin(isin)
            st.session_state["search_results"] = found
        res = st.session_state["search_results"]

        if res:
            with st.container(height=260, border=False):
                st.radio("Résultats", range(len(res)), index=None, key="sel",
                         format_func=lambda i: f"{res[i]['name']} — {res[i]['symbol']} "
                                               f"({res[i].get('asset_class') or 'n/d'})")
        elif isin:
            st.warning("Aucune source n'a trouvé cet ISIN (Yahoo, tentatives par place de "
                       "cotation, justETF). Utilisez l'onglet Ajout manuel avec le ticker exact.")
            # Un échec est mis en cache 24 h : ce bouton permet de relancer après une panne
            st.button("Réessayer", on_click=lookup_by_isin.clear)
        elif len(q) >= 2:
            st.caption("Aucun résultat.")

        i = st.session_state.get("sel")
        if res and i is not None and i < len(res) and res[i].get("asset_class") == "Fund":
            # Clé par symbole : le choix fait pour un fonds ne se reporte pas sur un autre
            st.selectbox("Catégorie factsheet", _FC_OPTS, key=f"s_fc_{res[i]['symbol']}")

        st.button("Ajouter au portefeuille", type="primary", use_container_width=True,
                  disabled=st.session_state.get("sel") is None or not res,
                  on_click=_on_search_add, args=(store, check_symbol))

    with t_manual:
        with st.form("manual_add", border=False):
            f1, f2 = st.columns(2)
            f1.text_input("Ticker", key="m_t")
            f2.text_input("Nom", key="m_n")
            f3, f4 = st.columns(2)
            f3.selectbox("Classe d'actifs", _AC_OPTS, key="m_c")
            f4.selectbox("Devise", _CCY_OPTS, key="m_d")
            f5, f6 = st.columns(2)
            f5.text_input("Secteur (optionnel)", key="m_s")
            f6.text_input("ISIN (optionnel)", key="m_i")
            st.selectbox("Catégorie factsheet", _FC_OPTS, key="m_fc")
            st.form_submit_button("Ajouter", on_click=_on_manual_add, args=(store, check_symbol),
                                  use_container_width=True)
