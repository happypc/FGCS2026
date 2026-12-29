#!/usr/bin/env python3
"""Výpočet tabuliek a čísel článku zo zverejnených číselných hodnotení.

    pip install -r requirements.txt
    python3 analyza/analyza.py            # výsledky zapíše do analyza/vysledky/

Vstupom sú len súbory v priečinku data/. Intervaly na úplnej sade sú v článku počítané výberom autorov rizík
s opakovaním. Príslušnosť rizika k autorovi sa nezverejňuje, preto skript pre úplnú sadu počíta len bodové hodnoty.
Intervaly na overovacej sade (výber rizík s opakovaním) počíta celé.
"""
import itertools
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.stats import t as studentovo_t
from sklearn.metrics import cohen_kappa_score

KOREN = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA, VYSTUP = os.path.join(KOREN, "data"), os.path.join(KOREN, "analyza", "vysledky")
CISELNE = ["p_pred", "d_pred", "p_po", "d_po"]          # pravdepodobnosť a dopad pred opatrením a po ňom
MECHANIZMUS = {"neznizuje": 0, "znizuje_pravdepodobnost": 1, "znizuje_nasledok": 2, "znizuje_oboje": 3}
PRIMERANOST = {"primerane": 1, "ciastocne": 2, "neprimerane": 3}
# Matica rizika 5 x 5 (riadok = pravdepodobnosť, stĺpec = dopad); 0 = riziko odstránené
MATICA = np.zeros((6, 6), int)
for _p, _riadok in enumerate([[1, 1, 2, 2, 3], [1, 2, 3, 3, 3], [2, 3, 3, 4, 4], [2, 3, 4, 4, 5], [3, 3, 4, 5, 5]], 1):
    MATICA[_p, 1:] = _riadok
UPLNA = ["ID01", "ID04", "ID06", "ID07", "ID12", "ID13"]  # modely merané na úplnej sade s hodnotami analytika aj bez nich
ZAKLAD = "ID01"                                           # základný komerčný model
KONSTANTA = np.array([3, 4, 2, 2.0])                      # odpoveď, ktorá riziko vôbec neberie do úvahy
HRANICA_NI, HRANICA_EKV = 0.5, 0.15                       # hranica non-inferiority a ekvivalencie (v stupňoch)
N_BOOT = 100_000

rizika = pd.read_csv(f"{DATA}/rizika.csv").set_index("id")
hodnotenia = pd.read_csv(f"{DATA}/hodnotenia.csv")
konfiguracie = pd.read_csv(f"{DATA}/konfiguracie.csv").set_index("konfiguracia")
referencia = pd.read_csv(f"{DATA}/referencia.csv")
overovacia = pd.read_csv(f"{DATA}/overovacia_sada.csv").set_index("riziko")
Q = {}                                                    # jednotlivé čísla uvedené v texte článku


def matica_hodnot(d, predpona=""):
    """Tabuľka -> pole riziko x 6 atribútov; neplatná odpoveď má NaN."""
    return np.column_stack([d[[predpona + a for a in CISELNE]].to_numpy(float),
                            d[predpona + "mechanizmus"].map(MECHANIZMUS), d[predpona + "primeranost"].map(PRIMERANOST)]).astype(float)


ANALYTIK = matica_hodnot(rizika)
_behy = {b: d.set_index("riziko") for b, d in hodnotenia.groupby("beh")}
OVER = overovacia.index.to_numpy()                        # poradie rizík overovacej sady


def beh(id_behu, rizika_id=None):
    d = _behy[id_behu].reindex(rizika.index if rizika_id is None else rizika_id)
    return matica_hodnot(d)


def uroven(X, a, b):
    chyba = np.isnan(X[:, a])
    z = np.nan_to_num(X).astype(int)
    return np.where(chyba, np.nan, MATICA[z[:, a], z[:, b]])


def predlozene(X, B):
    """Počet nezhôd, ktoré by sa predložili človeku (pravidlo z časti 3.2 článku).

    Rozdiel aspoň dvoch stupňov, iná úroveň v matici, iný mechanizmus alebo iná primeranosť opatrenia.
    Dopad po opatrení sa počíta, len ak ho aspoň jedna strana oproti stavu pred opatrením zmenila.
    """
    d = (abs(X[:, :4] - B[:, :4]) >= 2).astype(float)
    d[:, 3] *= (B[:, 3] != B[:, 1]) | (X[:, 3] != X[:, 1])
    n = (d.sum(1) + (uroven(X, 0, 1) != uroven(B, 0, 1)) + (uroven(X, 2, 3) != uroven(B, 2, 3))
         + (X[:, 4] != B[:, 4]) + (X[:, 5] != B[:, 5]))
    return np.where(np.isnan(X[:, 0]), np.nan, n)


def zhoda(X, Y):
    """Podiel rovnakých hodnôt P a D na riziko; NaN, ak niektorá odpoveď chýba."""
    return np.where(np.isnan(X[:, 0]) | np.isnan(Y[:, 0]), np.nan, (X[:, :4] == Y[:, :4]).mean(1))


def zhoda_dvojic(beh_zoznam):
    with warnings.catch_warnings():                       # riziko bez jedinej platnej dvojice ostane NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean([zhoda(a, b) for a, b in itertools.combinations(beh_zoznam, 2)], 0)


def uloz(tabulka, nazov):
    tabulka.round(4).to_csv(f"{VYSTUP}/{nazov}.csv")
    print(f"\n== {nazov}\n{tabulka.round(3).to_string()}")


def uplna_sada():
    """Časti 5.1 až 5.4: opakovanie, zhoda modelov, vplyv skrytia hodnôt analytika, predložené nezhody."""
    V = {i: beh(f"{i}-M1-R1") for i in ["ID01", "ID02", "ID04", "ID06", "ID07", "ID12", "ID13"]}
    B = {i: beh(f"{i}-M3-R1") for i in UPLNA}
    C = {i: beh(f"{i}-M5-R1") for i in ("ID07", "ID12", "ID13")}
    PV, PB, PC = ({i: predlozene(x, ANALYTIK) for i, x in d.items()} for d in (V, B, C))
    priznak = {i: np.where(np.isnan(p), np.nan, p > 0) for i, p in PV.items()}

    # Dva behy základného modelu na úplnej sade
    r1, r2 = beh("ID01-M1-R2"), V["ID01"]
    m = ~np.isnan(r1[:, 0]) & ~np.isnan(r2[:, 0])
    s8 = lambda X: np.column_stack([X, uroven(X, 0, 1), uroven(X, 2, 3)])
    rovnake = (s8(r1) == s8(r2))[m]
    f1, f2 = predlozene(r1, ANALYTIK)[m] > 0, predlozene(r2, ANALYTIK)[m] > 0
    Q.update(r1_all=100 * rovnake.mean(), r1_pn=100 * rovnake[:, :4].mean(), r1_k=cohen_kappa_score(f1, f2), r1_f1=f1.sum(), r1_f2=f2.sum())

    # Obr. 2: zhoda hodnôt a kappa príznaku predloženia medzi dvojicami modelov
    riadky = []
    for a, b in itertools.combinations(V, 2):
        m = ~np.isnan(priznak[a]) & ~np.isnan(priznak[b])
        riadky.append((a, b, (V[a][m, :4] == V[b][m, :4]).mean(), cohen_kappa_score(priznak[a][m], priznak[b][m])))
        Q[f"f2a_{a}_{b}"], Q[f"f2b_{a}_{b}"] = riadky[-1][2:]
    dvojice = pd.DataFrame(riadky, columns=["model_a", "model_b", "zhoda", "kappa"]).set_index(["model_a", "model_b"])
    uloz(dvojice, "obr2_zhoda_modelov")
    Q.update(f2_priem=dvojice.zhoda.mean(), f2_min=dvojice.zhoda.min(), f2_max=dvojice.zhoda.max(), f2_k=dvojice.kappa.mean())

    # Obr. 3: zhoda kritika s analytikom a rozklad na skrytie hodnôt a zmenu pravidla zdôvodnenia
    riadky, zmena = [], {}
    for i in UPLNA:
        v, b = zhoda(V[i], ANALYTIK), zhoda(B[i], ANALYTIK)
        c = zhoda(C[i], ANALYTIK) if i in C else np.full(len(v), np.nan)
        zmena[i] = b - v
        riadky.append((i, np.nanmean(v), np.nanmean(c) if i in C else np.nan, np.nanmean(b), np.nanmean(b - v)))
        Q[f"f3_{i}"] = np.nanmean(b - v)
        if i in C:
            Q[f"h_{i}"], Q[f"p_{i}"] = -np.nanmean(b - c), np.nanmean(c - v)
            Q[f"fc_{i}"] = 100 * np.mean(PC[i][~np.isnan(PC[i])] > 0)
    uloz(pd.DataFrame(riadky, columns=["model", "visible", "control", "blind", "blind_minus_visible"]).set_index("model"), "obr3_zhoda_s_analytikom")
    pv, pb = (zhoda_dvojic([d[i] for i in UPLNA]) for d in (V, B))
    Q.update(pm_V=np.nanmean(pv), pm_B=np.nanmean(pb), pm_d=np.nanmean(pv - pb))

    # Tab. 4: témy
    riadky, priemer = [], np.nanmean([zmena[i] for i in UPLNA], 0)
    podiel = lambda P, m: 100 * np.mean([np.mean(P[i][m & ~np.isnan(P[i])] > 0) for i in UPLNA])
    for tema in range(1, 11):
        m = rizika.tema.to_numpy() == tema
        e = [np.nanmean(zmena[i][m]) for i in UPLNA]
        riadky.append((tema, m.sum(), np.nanmean(priemer[m]), max(e), min(e), podiel(PV, m), podiel(PB, m)))
        Q.update({f"t4_{tema}_{k}": x for k, x in zip(("n", "m", "w", "s", "fv", "fb"), riadky[-1][1:])})
    uloz(pd.DataFrame(riadky, columns=["tema", "rizik", "zmena", "najslabsia", "najsilnejsia", "predlozene_visible_%", "predlozene_blind_%"]).set_index("tema"), "tab4_temy")

    # Tab. 5: predložené nezhody
    riadky = []
    for i in UPLNA:
        a, b = PV[i], PB[i]
        m = ~np.isnan(a) & ~np.isnan(b)
        riadky.append((i, np.nanmean(a), np.nanmean(b), np.mean((b - a)[m]), 100 * np.mean(a[~np.isnan(a)] > 0),
                       100 * np.mean(b[~np.isnan(b)] > 0), cohen_kappa_score(a[m] > 0, b[m] > 0)))
        Q.update({f"t5_{i}_{k}": x for k, x in zip(("pv", "pb", "d", "fv", "fb", "k"), riadky[-1][1:])})
    uloz(pd.DataFrame(riadky, columns=["model", "na_riziko_visible", "na_riziko_blind", "rozdiel", "podiel_visible_%", "podiel_blind_%", "kappa"]).set_index("model"), "tab5_predlozene_nezhody")


def overovacia_sada():
    """Časti 5.1, 5.5 a 5.6: opakovania, presnosť voči expertom, kvantizácia, zhoda s komerčnými modelmi."""
    g = np.random.default_rng(20261227)
    W = np.stack([np.bincount(g.integers(0, 100, 100), minlength=100) for _ in range(N_BOOT)]).astype(np.float32)
    ref = referencia.pivot(index="riziko", columns="atribut", values="referencia").loc[OVER, CISELNE].to_numpy(float)
    nezhoda = referencia.pivot(index="riziko", columns="atribut", values="nezhoda_expertov").loc[OVER, CISELNE].to_numpy(float)

    def odhad(D):
        """Priemer cez všetky položky s referenciou a 95 % interval (výber rizík s opakovaním)."""
        m = ~np.isnan(D)
        s, n = np.where(m, D, 0).sum(1), m.sum(1)
        return s.sum() / n.sum(), *np.percentile((W @ s) / (W @ n), [2.5, 97.5])

    X = {(M, i): beh(f"{i}-{M}-R1", OVER)[:, :4] for M in ("M2", "M4") for i in konfiguracie.index if f"{i}-{M}-R1" in _behy}

    # Tab. 6: priemerná absolútna chyba (MAE) a rozdiel oproti základnému modelu
    riadky = []
    for i in konfiguracie.index:
        r = {"konfiguracia": i, "model": konfiguracie.model[i], "vahy": konfiguracie.format_vah[i],
             "platne_%": 100 * np.mean([~np.isnan(X[M, i][:, 0]) for M in ("M2", "M4") if (M, i) in X])}
        for M, nazov in (("M2", "visible"), ("M4", "blind")):
            if (M, i) not in X:
                continue
            e = abs(X[M, i] - ref)
            r[f"mae_{nazov}"] = odhad(e)[0]
            r[f"rozdiel_{nazov}"], r[f"dolna_{nazov}"], r[f"horna_{nazov}"] = odhad(e - abs(X[M, ZAKLAD] - ref))
            if i >= "ID07":
                Q.update({f"t6_{i}_ok": r["platne_%"], f"t6_{i}_{M}_mae": r[f"mae_{nazov}"], f"t6_{i}_{M}_d": r[f"rozdiel_{nazov}"],
                          f"t6_{i}_{M}_l": r[f"dolna_{nazov}"], f"t6_{i}_{M}_u": r[f"horna_{nazov}"]})
        riadky.append(r)
    tab6 = pd.DataFrame(riadky).set_index("konfiguracia")
    uloz(tab6, "tab6_presnost")
    Q["umax"] = tab6.loc["ID07":, ["horna_visible", "horna_blind"]].max().max()
    Q["konst"], Q["konst_l"], Q["konst_u"] = odhad(abs(KONSTANTA - ref))
    Q["anm"], Q["anm_l"], Q["anm_u"] = odhad(abs(rizika.loc[OVER, CISELNE].to_numpy(float) - ref))
    print("\nnajvyššia horná hranica", round(Q["umax"], 3), "pri hranici non-inferiority", HRANICA_NI)

    # Vplyv skrytia hodnôt analytika na presnosť
    skrytie = pd.DataFrame({i: odhad(abs(X["M4", i] - ref) - abs(X["M2", i] - ref)) for i in konfiguracie.index if ("M4", i) in X},
                           index=["rozdiel", "dolna", "horna"]).T
    uloz(skrytie, "skrytie_a_presnost")

    # Kvantizácia: párový rozdiel a dva jednostranné testy ekvivalencie, úprava Benjaminiho-Hochberga
    riadky = []
    for a, dvojica in konfiguracie.dvojica.dropna().items():
        if a > dvojica:                                   # každá dvojica raz, kvantizovaná verzia prvá
            continue
        for M in ("M2", "M4"):
            d = np.nanmean(abs(X[M, a] - ref) - abs(X[M, dvojica] - ref), 1)
            d = d[~np.isnan(d)]
            n, se = len(d), d.std(ddof=1) / len(d) ** .5
            p = max(studentovo_t.sf((d.mean() + HRANICA_EKV) / se, n - 1), studentovo_t.cdf((d.mean() - HRANICA_EKV) / se, n - 1))
            riadky.append((a, dvojica, {"M2": "visible", "M4": "blind"}[M], d.mean(), se, n, p))
    kv = pd.DataFrame(riadky, columns=["kvantizovana", "plna", "podmienka", "rozdiel", "SE", "n", "p"])
    poradie = np.argsort(kv.p.to_numpy())
    kv.loc[poradie, "p_BH"] = np.minimum.accumulate((kv.p.to_numpy()[poradie] * len(kv) / np.arange(1, len(kv) + 1))[::-1])[::-1]
    uloz(kv.set_index(["kvantizovana", "plna", "podmienka"]), "kvantizacia")
    Q["q_n"] = int((kv.p_BH < .05).sum())
    bez = kv[kv.kvantizovana != "ID23"].rozdiel
    Q["q_min"], Q["q_max"] = bez.min(), bez.max()

    # Lineárne vážená kappa bez hodnôt analytika voči trom komerčným modelom
    def kappa(a, b):
        m = ~np.isnan(a) & ~np.isnan(b)
        return cohen_kappa_score(a[m].astype(int), b[m].astype(int), weights="linear", labels=range(6)) if len(set(a[m]) | set(b[m])) > 1 else 0
    K = pd.Series({i: np.mean([kappa(X["M4", i][:, j], X["M4", r][:, j]) for r in ("ID01", "ID04", "ID06") for j in range(4)])
                   for i in konfiguracie.index if i >= "ID07"}, name="kappa")
    uloz(K.to_frame(), "kappa_s_komercnymi_modelmi")
    Q.update(kap_min=K.min(), kap_max=K.max())

    # Opakované behy jedného modelu oproti rôznym modelom
    opak = {i: [beh(b, OVER) for b in sorted(_behy) if b.startswith(f"{i}-M2-R")] for i in ("ID01", "ID02", "ID04", "ID05", "ID06", "ID07")}
    v_modeli = {i: zhoda_dvojic(v) for i, v in opak.items()}
    Q.update({f"rep_{i}": np.nanmean(v) for i, v in v_modeli.items() if i != "ID07"})
    vnutri, medzi = np.nanmean(list(v_modeli.values()), 0), zhoda_dvojic([v[0] for v in opak.values()])
    Q["m_beh"], Q["m_mod"] = vnutri.mean(), medzi.mean()

    # Tab. 7 (časť): nezhoda expertov, dĺžka opisu a hodnota aktíva
    dlzka, hodnota = overovacia.loc[OVER, "dlzka_opisu_slov"], overovacia.loc[OVER, "hodnota_aktiva"].notna().to_numpy()
    Q.update(t7_dlzka=spearmanr(dlzka, nezhoda.mean(1).round(4))[0], t7_dopad=(nezhoda[:, 3] - nezhoda[:, 1]).mean(),
             t7_pravd=(nezhoda[:, 2] - nezhoda[:, 0]).mean(), t7_bez=nezhoda[~hodnota, 1].mean() - nezhoda[hodnota, 1].mean(),
             ref=int(referencia.referencia.notna().sum()))


def subeznost():
    """Tab. 3: súbežné požiadavky oproti sériovému behu tých istých požiadaviek."""
    riadky = []
    for b, d in pd.read_csv(f"{DATA}/subeznost.csv").groupby("beh"):
        s, p = matica_hodnot(d, "serial_"), matica_hodnot(d, "subezne_")
        m = ~np.isnan(s[:, 0]) & ~np.isnan(p[:, 0])
        trvanie = d.koniec_s.max() - d.zaciatok_s.min()
        A = ANALYTIK[rizika.index.get_indexer(d.riziko[m])]
        f1, f2 = predlozene(s[m], A) > 0, predlozene(p[m], A) > 0
        riadky.append((b, len(d), d.serial_latencia_s.mean() / (trvanie / len(d)), 100 * d.rovnaky_text.mean(), 100 * (s[m] != p[m]).mean(),
                       100 * np.mean(~np.isnan(p[:, 0])), 100 * np.mean(f1 != f2), cohen_kappa_score(f1, f2)))
        k = b.replace("-R", "-")
        Q.update({f"t3_{k}_{n}": x for n, x in zip(("zr", "txt", "zm", "pp"), riadky[-1][2:6])})
    uloz(pd.DataFrame(riadky, columns=["beh", "poziadaviek", "zrychlenie", "rovnaky_text_%", "zmenene_hodnoty_%", "platne_%",
                                       "zmeneny_priznak_%", "kappa_priznaku"]).set_index("beh"), "tab3_subeznost")


def jednostupnove_nezhody():
    """Časť 5.4: podiel nezhôd v úrovni rizika, pri ktorých sa pravdepodobnosť ani dopad nelíšia o viac než jeden stupeň.

    Stav pred opatrením a po ňom sa posudzuje zvlášť; odstránené riziko (0) je samostatná úroveň.
    """
    riadky = []
    behy = pd.read_csv(f"{DATA}/behy.csv").set_index("beh")
    for b, r in behy[behy.sada == "úplná"].iterrows():
        if b not in _behy:                                # beh bez vlastných odpovedí
            continue
        X = beh(b)
        m = ~np.isnan(X[:, 0])
        X, A = X[m], ANALYTIK[m]
        ina = np.column_stack([uroven(X, i, i + 1) != uroven(A, i, i + 1) for i in (0, 2)])
        do_1 = np.column_stack([abs(X[:, i:i + 2] - A[:, i:i + 2]).max(1) <= 1 for i in (0, 2)])
        n, n1 = ina.sum(), (ina & do_1).sum()
        riadky.append((b, r.konfiguracia, konfiguracie.model[r.konfiguracia], r.podmienka, r.meranie, n, n1, 100 * n1 / n))
        k = b.replace("-R", "-")
        Q.update({f"j1_{k}_{nazov}": x for nazov, x in zip(("n", "n1", "p"), riadky[-1][5:])})
    j1 = pd.DataFrame(riadky, columns=["beh", "konfiguracia", "model", "podmienka", "meranie", "nezhody_urovne", "jednostupnove", "podiel_%"]).set_index("beh")
    uloz(j1, "jednostupnove_nezhody")
    Q.update(j1_min=j1["podiel_%"].min(), j1_max=j1["podiel_%"].max())


if __name__ == "__main__":
    os.makedirs(VYSTUP, exist_ok=True)
    uplna_sada()
    overovacia_sada()
    subeznost()
    jednostupnove_nezhody()
    with open(f"{VYSTUP}/cisla.json", "w", encoding="utf-8") as f:
        json.dump({k: round(float(v), 6) for k, v in Q.items()}, f, ensure_ascii=False, indent=1)
    print(f"\n{len(Q)} čísel -> analyza/vysledky/cisla.json")
