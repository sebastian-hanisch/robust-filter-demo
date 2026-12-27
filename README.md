# Robuster Filter: GPS-Ausreißer, ohne echte Manöver zu verwerfen – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-robust-filter-demo.streamlit.app/)**

Viertes Stück der Linie **Zustandsschätzung und Filter** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“.
Es setzt [Kalman-Filter](https://github.com/sebastian-hanisch/kalman-filter-demo) fort und behebt dessen benennbare Schwäche **Gauß-Rauschen ohne Ausreißer**: ein einzelner GPS-Sprung wird
wie jede andere Messung eingearbeitet. Vier Filter laufen nebeneinander (ungeschützt, hartes Tor, Tor mit Rückfall, Huber-Gewichtung) auf derselben Fahrt, optional mit Bremsmanöver.
Im Unterschied zu den Fall-Demos zeigt die Demo ein einziges Thema an einem wachsenden Beispiel.

## Warum dieses Problem

Echte GPS-Daten haben Ausreißer (Mehrwegeffekte, Abschattung, Sprünge). Schutz dagegen hat ein Dilemma: auch eine **echte** Abweichung vom Modell, etwa ein Bremsmanöver, erscheint dem Filter als
Messung, die nicht zur Vorhersage passt. Anders als ein einzelner Ausreißer wächst sie: beim Bremsen um 8 m/s in 5 s liegt das Fahrzeug nach 1 s 0,8 m, nach 5 s 20 m und nach 10 s 60 m hinter dem Weg bei gleicher Geschwindigkeit. Die Kernfrage: **Wann hilft der Schutz, wann schadet er, und welche der gängigen Regeln überlebt ein echtes Manöver?**

## Modell

Dasselbe Modell wie im Kalman-Filter-Stück (1D, Position und Geschwindigkeit, GPS mit Rauschen); nur GPS, kein Radsensor. Ausreißer: ein Anteil $p$ der Messungen hat
einen Fehler mit 80 m Streuung statt des normalen Rauschens (Mischverteilung). Manöver: Geschwindigkeitsabnahme von $\Delta v$ verteilt auf 5 s ab Sekunde 60. Die Rauschwerte kennt der Filter.
Schutz über die NIS (normiertes Innovationsquadrat): hartes Tor (NIS über Chi-Quadrat-Quantil → verwerfen), Tor mit Rückfall (nach 5 Ablehnungen in Folge neu aufsetzen), Huber (Messvarianz um
$\max(1, |u|/c)$ vergrößern, $c = 1{,}96$). Formeln im 📐-Expander, Kern in `rbf_algorithm.py`. Die erste Messung ist nie ein Ausreißer (der Filter muss irgendwo starten).

## Methodik

Drei Experimente auf Knopfdruck, je über 40 feste Fahrten (`SWEEP_SEEDS`):

1. Ausreißeranteil von 0 bis 20 %: Positionsfehler der vier Filter.
2. Manöverstärke von 0 bis 10 m/s, ohne und mit Ausreißern: Fehler und Anteil verlorener Fahrten.
3. Torbreite (90 bis 99,99 %) bei 5 % Ausreißern und 6 m/s Manöver: das Dilemma zu enger und zu weiter Tore.

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen: GPS 10 m, Fahrunruhe 0,3 m/s², Tor 99 %, Median des Positionsfehlers (RMSE) über 40 feste Fahrten; `tests/test_claims.py` rechnet jede nach.

| Frage | Befund |
|---|---|
| Was bringt der Schutz bei Ausreißern? | Ohne Schutz steigt der Fehler von **4,5 m** (keine Ausreißer) auf **9,0 m** bei 5 % und **15,2 m** bei 20 %; das Tor hält ihn bei **4,8 m** und **5,8 m**, Huber bei **7,0 m** bei 20 %. |
| Was kostet er ohne Ausreißer? | Das Tor **4,8 m** gegen **4,5 m** ungeschützt (etwa 6 % mehr); Huber praktisch nichts. |
| Echtes Bremsmanöver (8 m/s, keine Ausreißer) | Ungeschützt **7,4 m**; das **harte Tor verliert in etwa 60 % der Fahrten die Spur** (Median des Positionsfehlers über 100 m); Tor mit Rückfall **10,0 m**; Huber **8,0 m**. Bei 10 m/s verliert das harte Tor 39 von 40 Fahrten. |
| Ausreißer und Manöver zugleich (8 m/s, 5 %) | Huber **8,5 m**, Tor mit Rückfall **10,3 m**, ungeschützt **10,6 m**, hartes Tor verliert 65 % der Fahrten. |
| Wie breit soll das Tor sein? | Bei 90 % verliert das harte Tor 78 % der Fahrten (im Mittel 56 echte Messungen je Fahrt zu Unrecht abgelehnt, mit Rückfall 19); bei 99,99 % fängt das Tor mit Rückfall nur noch **60 %** der Ausreißer gegen **77 %** bei 90 % (hartes Tor: 60 % gegen 82 %). Der Rückfall bleibt überall unter 10 m. |
| Tatsächliche Ablehnungsrate | Auf sauberen Daten (100 Fahrten) überschreitet die NIS des ungeschützten Filters das 95-%-Quantil in 4,8 % und das 99-%-Quantil in 1,1 % der Fälle; das laufende harte Tor lehnt als 95-%-Tor 7,0 % ab, als 99-%-Tor 1,1 %. |

## Ehrliche Grenzen

- **Die Wahrheit ist das Modell.** Fahrt, Rauschen und Ausreißerverteilung sind simuliert; die Demo zeigt, was die Regeln unter diesen Annahmen leisten, nicht, wie sie auf echten Spuren abschneiden.
- **Der Rückfall ist eine Wahl.** Fünf Ablehnungen in Folge sind eine einfache Regel; andere Rückfallregeln (Zeitfenster, Mehrheitsentscheid) können anders abschneiden und sind nicht getestet.
- **Huber ist hier eine Vereinfachung.** Die Gewichtung vergrößert die Messvarianz um $|u|/c$; sie entspricht der Huber-Verlustfunktion nur näherungsweise.
- **Im Manöver ohne Ausreißer ist der ungeschützte Filter besser als jede Schutzregel** (8 m/s: 7,4 m gegen 8,0 m und 10,0 m). Mit 5 % Ausreißern gilt das nicht (Huber 8,5 m, Tor mit Rückfall 10,3 m, ungeschützt 10,6 m). Schutz hat einen Preis, der mit der Zahl echter Abweichungen steigt; die naheliegende Antwort, ein IMM mit mehreren Bewegungsmodellen, zeigt die [IMM-Demo](https://github.com/sebastian-hanisch/imm-demo) dieser Linie (mit Tor 5,8 m gegen 9,8 m bei Huber im starken Manöver).
- **Kein Radsensor.** Der Radsensor würde das Manöver direkt zeigen und die Unterscheidung erleichtern.
- **Wenige Prozentpunkte sind Zufall.** Bei 40 Fahrten sind einzelne Prozentpunkte beim Anteil verlorener Fahrten nicht belastbar.

## Verifikation

- **Kern:** NIS, Korrektur, Tor-Entscheidung, Huber-Faktor, Rückfall-Zähler gegen Handrechnung auf der Mini-Instanz (`tests/test_algorithm.py`), Randfälle (erste Messung, unbekannte Art, harte Sperre nach dauerhaftem Sprung).
- **Orakel** (`tests/test_oracle_robust_filter.py`, anderer Rechenweg): Tor-Schwelle gegen `scipy.stats.chi2.ppf`; Überschreitungsrate der NIS auf sauberen Daten gleich 1 − Quantil; Grenzfälle (unendlich weites Tor und unendliche Huber-Schwelle sind der ungeschützte Filter); **eine Korrektur gegen den exakten Posterior bei Ausreißer-Mischung** (numerische Integration); angezeigte Kennzahlen gegen unabhängige Neuberechnung.
- **Zahlen im README:** `tests/test_claims.py`.
- **Oberfläche:** AppTest-Rauchtest (jeder Button, Regler an Minimum und Maximum, jede Torbreite, Experiment-Knöpfe) und Footer-Test.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App (Skelett nach DEMO-PLAYBOOK §2) |
| `rbf_algorithm.py` | Kern: Modell, NIS, Korrektur, Tor-Schwelle, Huber-Faktor, Filterlauf mit vier Arten |
| `rbf_scenario.py` | Fahrt, Messungen mit Ausreißern, Manöver (ein Generator, Regler schwellen denselben Zufall) |
| `rbf_evaluation.py` | Kennzahlen, Sweeps über die festen Fahrten |
| `rbf_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `rbf_presets.py` | Permalink (Begrenzen/Einrasten), Presets, Zufalls-Seed-Button |
| `rbf_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `rbf_pdf_export.py` | PDF-Auswertung (fpdf2) |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit bzw. Laufzeit plus pytest |
| `tests/` | Einheiten, Orakel, Behauptungen, Presets, AppTest, Footer |

## Bewusst nicht umgesetzt

- **Student-t-Filter:** nicht umgesetzt. Mehrmodell-Ansätze (IMM) zeigt die [IMM-Demo](https://github.com/sebastian-hanisch/imm-demo).
- **Radsensor, echte GPS-Spuren, Straßennetz:** nicht eingebunden.
- **Optimale Wahl von Rückfall und Schwelle:** die Demo zeigt das Dilemma, nicht die beste Einstellung.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy und fpdf2.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
