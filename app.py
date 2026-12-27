"""Robuster Filter: GPS-Ausreißer, ohne echte Manöver zu verwerfen - interaktive Konzept-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Dieselbe Fahrt wie im Kalman-Filter-Stück, aber ein Teil der GPS-Messungen sind Ausreißer, und das Fahrzeug bremst optional. Vier Filter
laufen nebeneinander: ohne Schutz, mit hartem Tor, mit Tor und Rückfall, mit Huber-Gewichtung.

Lauffähig mit: streamlit run app.py
"""

import streamlit as st

import rbf_constants as C
import rbf_evaluation as ev
from rbf_evaluation import Settings, analyse
from rbf_pdf_export import build_pdf
from rbf_presets import (
    apply_preset,
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sync_query_params,
)
from rbf_visualization import build_error_chart, build_gate_sweep, build_maneuver_sweep, build_measurement_chart, build_outlier_sweep

st.set_page_config(page_title="Robuster Filter – Sebastian Hanisch", layout="wide")


def de(x, nd=1):
    """Dezimalkomma statt Punkt."""
    return f"{x:.{nd}f}".replace(".", ",")


def pct(x):
    return f"{100 * x:.0f} %"


def gate_label(p):
    return f"{100 * p:g} %".replace(".", ",")


@st.cache_data(show_spinner=False)
def _analysis(settings):
    return analyse(settings)


@st.cache_data(show_spinner=False)
def _sweep_outliers(settings):
    return ev.sweep_outliers(settings)


@st.cache_data(show_spinner=False)
def _sweep_maneuver(settings):
    return ev.sweep_maneuver(settings)


@st.cache_data(show_spinner=False)
def _sweep_gate(settings):
    return ev.sweep_gate(settings)


def run_experiment(key, fn, settings, label):
    """Teure Sweeps nur auf Knopfdruck: das Ergebnis bleibt sichtbar, solange die Einstellungen gleich bleiben."""
    if st.button(label, key=f"run_{key}"):
        st.session_state[f"done_{key}"] = settings
    if st.session_state.get(f"done_{key}") != settings:
        st.info("Noch nicht gerechnet für diese Einstellungen. Der Knopf startet die Rechnung (wenige Sekunden); danach bleibt das Ergebnis stehen.")
        return None
    with st.spinner("Rechne … (je nach Rechner wenige Sekunden)"):
        return fn(settings)


st.title("🛡️ Robuster Filter: GPS-Ausreißer, ohne echte Manöver zu verwerfen")
st.markdown(
    """
Der Kalman-Filter geht von **gaußschem Rauschen** aus: kleine Fehler sind häufig, große extrem selten. Echte GPS-Daten haben aber **Ausreißer** (Mehrwegeffekte, Abschattung, Sprünge),
und ein einziger davon wird vom Filter wie jede andere Messung eingearbeitet und zieht die Schätzung weit weg. Drei Schutzmaßnahmen laufen hier neben dem ungeschützten Filter: ein hartes **Tor** (Messungen mit zu großer Abweichung
vom Erwarteten werden verworfen), ein Tor mit **Rückfall** (nach mehreren Ablehnungen in Folge setzt der Filter neu auf) und eine **Huber-Gewichtung** (große Abweichungen zählen weniger,
werden aber nicht ignoriert). Das Dilemma: auch eine echte **Abweichung vom Modell**, etwa ein Bremsmanöver, erscheint dem Filter als Messung, die nicht zur Vorhersage passt.
Die Demo ist das vierte Stück der Linie **Zustandsschätzung und Filter**. Im Unterschied zu den Fall-Demos zeigt sie ein einziges Thema an einem wachsenden Beispiel.

Weiter unten: drei Experimente (**🔬**), **🚧 Wo die Annahmen enden** und der Expander **📐 Mathematische Formulierung**.
"""
)

with st.expander("So funktionieren die drei Schutzmaßnahmen", expanded=True):
    st.markdown(
        """
Der Filter sagt vor jeder Messung voraus, wo sie liegen sollte, und weiß, wie unsicher er dabei ist. Die **Abweichung** der Messung davon, in Einheiten dieser
Unsicherheit, entscheidet:

1. **Hartes Tor:** Liegt die Abweichung außerhalb eines Bereichs (hier: er soll 99 % der echten Messungen durchlassen), wird die Messung **verworfen**. Der Filter sagt nur noch voraus.
2. **Tor mit Rückfall:** Wie das harte Tor, aber nach **5 Ablehnungen in Folge** glaubt der Filter seiner Vorhersage nicht mehr und startet bei der aktuellen Messung neu.
3. **Huber-Gewichtung:** Messungen innerhalb der Schwelle zählen voll; **darüber** wird die Messvarianz entsprechend der Abweichung vergrößert, die Messung zählt weniger, aber sie zählt.

**Das Dilemma:** Ausreißer und echte Bewegung abseits des Modells zeigen sich beide als Abweichung von der Vorhersage. Der Unterschied liegt im Verlauf: ein Ausreißer ist einmalig,
ein Manöver wächst und bleibt.
        """
    )

st.caption("🎯 Schnellstart – ein Beispielszenario laden:")
cols = st.columns(len(C.PRESETS))
for col, name in zip(cols, C.PRESETS):
    with col:
        st.button(name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}")

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    st.header("⚙️ Einstellungen")
    st.markdown("**Die Messung**")
    sigma_z = st.slider("GPS-Rauschen (m)", *bounds("sigma_slider"), key="sigma_slider", step=0.5,
                        help="Streuung der normalen GPS-Messungen um die wahre Position. Der Filter kennt diesen Wert.")
    out = st.slider("Ausreißeranteil", *bounds("out_slider"), key="out_slider", step=0.01, format="%.2f",
                    help="Anteil der Messungen, die statt des normalen Rauschens einen Fehler mit 80 m Streuung haben. 0,05 heißt: jede zwanzigste.")
    st.markdown("**Die Fahrt**")
    dv = st.slider("Bremsmanöver (m/s)", *bounds("dv_slider"), key="dv_slider", step=1.0,
                   help="Geschwindigkeitsabnahme beim Manöver ab Sekunde 60, verteilt auf 5 s. Null heißt: gleichmäßige Fahrt.")
    q = st.slider("Fahrunruhe (m/s²)", *bounds("q_slider"), key="q_slider", step=0.05,
                  help="Beschleunigungsrauschen der Fahrt; der Filter kennt den wahren Wert.")
    st.markdown("**Das Tor**")
    gate = st.select_slider("Tor lässt echte Messungen durch", C.GATE_CHOICES, key="gate_select", format_func=gate_label,
                            help="Je höher, desto weiter das Tor: weniger echte Messungen werden verworfen, aber auch weniger Ausreißer gefangen.")
    seed = st.number_input("Zufalls-Seed der Fahrt", *bounds("seed_input"), key="seed_input", step=1)
    st.button("🎲 Neue Fahrt generieren", width="stretch", on_click=randomize_seed)

sync_query_params({"sigma_slider": float(sigma_z), "out_slider": float(out), "dv_slider": float(dv), "q_slider": float(q),
                   "gate_select": float(gate), "seed_input": int(seed)})

settings = Settings(float(sigma_z), float(out), float(dv), float(q), float(gate), int(seed))
a = _analysis(settings)

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis")
m = st.columns(4)
# Delta immer als „mein Wert minus Referenz“; die Farbe regelt delta_color="inverse" (Vorzeichen-Falle, DEMO-PLAYBOOK §2).
for col, k in zip(m, C.KINDS):
    delta = "Referenz" if k == "kf" else f"{a.rmse[k] - a.rmse['kf']:+.1f} m gegen ungeschützt".replace(".", ",")
    suffix = "  ⚠ verloren" if a.lost[k] else ""
    col.metric(C.KIND_LABELS[k], f"{de(a.rmse[k])} m{suffix}", delta=delta, delta_color="off" if k == "kf" else "inverse",
               help="Wurzel des mittleren quadratischen Positionsfehlers (RMSE) ab Sekunde 10. „Verloren“: Endfehler über 50 m.")

st.markdown("**Positionsfehler über die Zeit**")
st.plotly_chart(build_error_chart(a), width="stretch", key="error_chart")
st.markdown("**Was das Tor sieht** – jede GPS-Messung als Fehler gegen die Wahrheit: rot die echten Ausreißer, Kreuze die vom Tor (mit Rückfall) abgelehnten Messungen.")
st.plotly_chart(build_measurement_chart(a), width="stretch", key="measurement_chart")

st.download_button("📄 Auswertung als PDF", data=build_pdf(a), file_name="robuster_filter_auswertung.pdf", mime="application/pdf", key="pdf_button")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wann hilft der Schutz, und wann schadet er?")
tp = a.caught["gate_reset"]
fp = a.false_rej["gate_reset"]
if a.lost["gate"] or a.rmse["gate"] > 3 * a.rmse["kf"]:
    st.warning(
        f"**Das harte Tor hat die Spur verloren** (Fehler {de(a.rmse['gate'])} m gegen {de(a.rmse['kf'])} m ungeschützt): es hält die echte Bewegung für Ausreißer und verwirft sie weiter, "
        f"obwohl die Vorhersage längst falsch ist. Tor mit Rückfall: {de(a.rmse['gate_reset'])} m, Huber: {de(a.rmse['huber'])} m."
    )
else:
    protective = ("gate", "gate_reset", "huber")
    helped = [C.KIND_LABELS[k] for k in protective if a.rmse[k] < 0.9 * a.rmse["kf"]]
    hurt = [C.KIND_LABELS[k] for k in protective if a.rmse[k] > 1.1 * a.rmse["kf"]]
    numbers = (f"ungeschützt {de(a.rmse['kf'])} m, hartes Tor {de(a.rmse['gate'])} m, Tor mit Rückfall {de(a.rmse['gate_reset'])} m, Huber {de(a.rmse['huber'])} m")
    if helped and not hurt:
        st.success(f"**Der Schutz lohnt sich:** {numbers}. Das Tor fing {tp} von {a.n_true_out} echten Ausreißern und lehnte {fp} echte Messungen zu Unrecht ab.")
    elif helped:
        st.success(
            f"**Es kommt auf die Regel an:** {numbers}. Geholfen hat: {', '.join(helped)}. Geschadet hat: {', '.join(hurt)} "
            f"(das Tor mit Rückfall fing {tp} von {a.n_true_out} echten Ausreißern und lehnte {fp} echte Messungen zu Unrecht ab)."
        )
    elif hurt:
        st.info(f"**Hier schadet der Schutz:** {numbers}. Es gibt kaum Ausreißer, aber echte Abweichungen, die der Schutz für Ausreißer hält ({fp} abgelehnte echte Messungen).")
    else:
        st.info(f"**Hier gibt es kaum etwas zu schützen:** {numbers}.")
st.caption("Eine einzelne Fahrt zeigt nur, was hier passiert ist; die Experimente unten mitteln über 40 feste Fahrten.")

st.markdown("---")

# --- Experimente ---------------------------------------------------------------------------------------------------------------------------

st.subheader("🔬 Experiment 1: Wie viel bringt der Schutz bei steigendem Ausreißeranteil?")
st.caption(f"Median über {len(C.SWEEP_SEEDS)} feste Fahrten; Manöver, Rauschen und Tor wie in der Seitenleiste, der Ausreißeranteil läuft von 0 bis 20 %.")
rows = run_experiment("outliers", _sweep_outliers, settings, f"▶ Experiment 1 rechnen ({len(C.OUT_SWEEP) * len(C.SWEEP_SEEDS)} Fahrten)")
if rows is not None:
    st.plotly_chart(build_outlier_sweep(rows), width="stretch", key="outlier_chart")
    r0, r_hi = rows[0], rows[-1]
    st.info(
        f"Ohne Ausreißer kostet der Schutz etwas: Tor {de(r0['gate']['rmse'], 2)} m und Huber {de(r0['huber']['rmse'], 2)} m gegen {de(r0['kf']['rmse'], 2)} m ungeschützt. "
        f"Bei {pct(r_hi['out'])} Ausreißern liegt der ungeschützte Filter bei {de(r_hi['kf']['rmse'])} m, das Tor bei {de(r_hi['gate']['rmse'])} m, Huber bei {de(r_hi['huber']['rmse'])} m."
    )

st.subheader("🔬 Experiment 2: Und wenn das Fahrzeug wirklich bremst?")
st.caption(
    f"Median über {len(C.SWEEP_SEEDS)} feste Fahrten und Anteil verlorener Fahrten (Endfehler über {C.FAIL_ERR:.0f} m); links ohne Ausreißer, rechts mit dem Ausreißeranteil der Seitenleiste. "
    "Die Achse ist logarithmisch."
)
mrows = run_experiment("maneuver", _sweep_maneuver, settings, f"▶ Experiment 2 rechnen ({2 * len(C.DV_SWEEP) * len(C.SWEEP_SEEDS)} Fahrten)")
if mrows is not None:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Ohne Ausreißer**")
        st.plotly_chart(build_maneuver_sweep(mrows, dirty=False), width="stretch", key="maneuver_clean_chart")
    with c2:
        st.markdown("**Mit Ausreißern**")
        st.plotly_chart(build_maneuver_sweep(mrows, dirty=True), width="stretch", key="maneuver_dirty_chart")
    hi = next(r for r in mrows if r["dv"] == 8.0)
    top = mrows[-1]
    lost_reset = max(r["clean"]["gate_reset"]["lost"] for r in mrows)
    lost_huber = max(r["clean"]["huber"]["lost"] for r in mrows)
    if lost_reset == 0 and lost_huber == 0:
        rescue = ("Der Rückfall rettet die Spur, kostet aber Genauigkeit; Huber verliert in keiner dieser Fahrten die Spur, ist im Manöver aber ebenfalls "
                  "schlechter als der ungeschützte Filter.")
    else:
        rescue = (f"Bei diesen Einstellungen verliert über alle Manöverstärken auch der Schutz die Spur: Tor mit Rückfall in höchstens {pct(lost_reset)}, "
                  f"Huber in höchstens {pct(lost_huber)} der Fahrten ohne Ausreißer.")
    st.info(
        f"Bei einer Abnahme von 8 m/s ohne Ausreißer: ungeschützt {de(hi['clean']['kf']['rmse'])} m, hartes Tor **{de(hi['clean']['gate']['rmse'])} m** "
        f"({pct(hi['clean']['gate']['lost'])} der Fahrten verloren), Tor mit Rückfall {de(hi['clean']['gate_reset']['rmse'])} m, Huber {de(hi['clean']['huber']['rmse'])} m. "
        f"Bei 10 m/s: hartes Tor {pct(top['clean']['gate']['lost'])} verloren. {rescue}"
    )

st.subheader("🔬 Experiment 3: Wie breit soll das Tor sein?")
st.caption(
    f"Feste Anordnung: 5 % Ausreißer und ein Manöver von 6 m/s, {len(C.SWEEP_SEEDS)} feste Fahrten; die übrigen Regler wie in der Seitenleiste. Links ein enges, rechts ein weites Tor."
)
grows = run_experiment("gate", _sweep_gate, settings, f"▶ Experiment 3 rechnen ({len(C.GATE_CHOICES) * len(C.SWEEP_SEEDS)} Fahrten)")
if grows is not None:
    st.plotly_chart(build_gate_sweep(grows), width="stretch", key="gate_chart")
    tight, wide = grows[0], grows[-1]
    st.info(
        f"Ein enges Tor ({gate_label(tight['g'])}) verwirft im Manöver so viele echte Messungen, dass das harte Tor in {pct(tight['hard']['lost'])} der Fahrten die Spur verliert "
        f"(das Tor mit Rückfall lehnt dort im Mittel {tight['false_rej']:.0f} echte Messungen je Fahrt zu Unrecht ab); ein weites Tor ({gate_label(wide['g'])}) mit Rückfall fängt nur noch {pct(wide['caught'])} der Ausreißer. "
        "Es gibt keine Einstellung, die beides löst."
    )

st.markdown("---")

# --- Grenzen -------------------------------------------------------------------------------------------------------------------------------

st.subheader("🚧 Wo die Annahmen enden")
st.markdown(
    """
| Annahme | Was passiert, wenn sie verletzt ist | Wer setzt an |
|---|---|---|
| **Ausreißer sind einzeln und selten** | Treten sie in Serien auf (Tunnelausgang, längere Abschattung), verwirft das Tor mehrere in Folge und gerät in dasselbe Problem wie beim Manöver. | Rückfallregeln, Modelle mit mehreren Zuständen |
| **Das Bewegungsmodell stimmt** | Bei einem echten Manöver wächst die Abweichung von der Vorhersage, und Tor oder Gewichtung behandeln die Messungen wie Ausreißer. Der Rückfall setzt neu auf, kostet aber Genauigkeit. | Mehrere Bewegungsmodelle (IMM) |
| **Der erste Messwert ist brauchbar** | Ein Ausreißer genau als Startwert lässt das Tor jede folgende echte Messung verwerfen. Hier ist die erste Messung deshalb nie ein Ausreißer. | Initialisierung aus mehreren Messungen |
| **Das normale Rauschen ist bekannt** | Wird es zu klein angenommen, verwirft das Tor auch echte Messungen. | Konsistenzprüfung (siehe Kalman-Filter) |
| **Nur die Vergangenheit** | Ein Glätter könnte mit Blick in die Zukunft Ausreißer und Manöver leichter unterscheiden. | Glätter mit Ausreißerbehandlung |
"""
)

st.markdown("---")

with st.expander("📐 Mathematische Formulierung"):
    st.markdown(
        r"""
**Modell.** Wie im ersten Stück: $x_{k+1} = F x_k + w_k$, GPS $z_k = s_k + \varepsilon_k$. Mit Ausreißern: $\varepsilon_k \sim (1-p)\,\mathcal N(0, \sigma_z^2) + p\,\mathcal N(0, \sigma_{out}^2)$
(Mischung aus normalem und breitem Rauschen, $p$ = Ausreißeranteil, $\sigma_{out} = 80$ m).

**Innovation und NIS.** $\nu_k = z_k - h^\top\hat x_{k|k-1}$, $S_k = h^\top P_{k|k-1}h + \sigma_z^2$, $\mathrm{NIS}_k = \nu_k^2/S_k$. Bei ehrlichem Filter und ohne Ausreißer ist $\mathrm{NIS}_k \sim \chi^2_1$.

**Hartes Tor.** Die Messung wird nur eingearbeitet, wenn $\mathrm{NIS}_k \le \gamma$ mit $\gamma = \chi^2_{1;\,\pi}$ (Quantil $\pi$, z. B. 0,99): bei $\pi = 0{,}99$ werden 1 % der echten Messungen abgelehnt.
**Mit Rückfall:** nach 5 Ablehnungen in Folge wird $\hat x \leftarrow (z_k, \hat v)$, $P \leftarrow \mathrm{diag}(\sigma_z^2, \sigma_{v,0}^2)$ gesetzt.

**Huber-Gewichtung.** Mit $u_k = \nu_k/\sqrt{S_k}$ und der Schwelle $c = 1{,}96$ wird die Messvarianz um $\lambda_k = \max(1, |u_k|/c)$ vergrößert: $r_k = \lambda_k\,\sigma_z^2$. Das entspricht näherungsweise dem Einfluss
der Huber-Verlustfunktion: quadratisch bis $c$, danach linear.

**Hinweis.** Die verwendeten Verfahren sind Standardbausteine; die Demo bildet sie vereinfacht nach (Tor über das Chi-Quadrat-Quantil, Huber-Gewichtung der Messvarianz). Keine Zahl der Demo stammt aus der Literatur, alle sind gemessen.
        """
    )

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
