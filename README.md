# Balkan Trillers – synthetische Daten für Ornament-Erkennung

Ziel: ein Modell, das eine Akkordeon-Aufnahme hört und aufschreibt, welche Noten
und Ornamente (Triller, Mordent …) gespielt wurden.

## Konzept

Aus einem zufällig erzeugten „Notenblatt“ (einer Liste von Noten in Python)
entstehen **zwei Dinge**: die Frage und die richtige Antwort.

```
                         Notenblatt
                  G5 · Pause · G5 mit Triller · A#5
                   /                          \
        Tokens (Antwort)                  Audio (Frage)
  NOTE_G5 TIME_400 REST TIME_200 …        Akkordeon-Klang + Handy-Effekte
                   |                            |
        Token-IDs  [1, 39, 69, …]         Spektrogramm-Vektoren
                   \                          /
                    ───── Training: ─────────
               Modell hört das Audio und soll die Tokens schreiben
```

---

## Wie Noten als Tokens dargestellt werden

| Was | Tokens | Beispiel |
|---|---|---|
| normale Note | Tonhöhe + Dauer | `NOTE_G5 TIME_400` |
| Note mit Ornament | Ornament + Hauptnote + Abstand + Dauer | `ORN_TRILL_UD NOTE_G5 UP_1 DOWN_2 TIME_1550` |
| Pause | Pause + Dauer | `REST TIME_200` |

- `TIME_x` = Dauer in Millisekunden, auf 50 ms gerundet.
- `UP_x` / `DOWN_x` = Abstand der Hilfsnote nach oben / unten in Halbtönen.
- Eine Note mit Ornament hat **eine** Dauer für die ganze Note. Die einzelnen schnellen Triller-Töne stehen nicht in den Tokens.
- Jeder Satz beginnt mit `<bos>` und endet mit `<eos>`.

Beispiel:

```
<bos> NOTE_D5 TIME_200  REST TIME_350  ORN_PRALL NOTE_A#4 UP_2 TIME_650  NOTE_D5 TIME_450 <eos>
      └─ Note ──────┘   └─ Pause ───┘  └──── Note mit Pralltriller ───┘  └─ Note ──────┘
```

## Welche Ornamente es gibt

M = Hauptnote, U = Hilfsnote oben, L = Hilfsnote unten. Alle beginnen auf der Hauptnote.

| Ornament | Muster | Beispiel auf D5 | Abstände | Varianten |
|---|---|---|---|---|
| `PRALL` (Pralltriller) | M U M | D5 E5 D5 | oben 1, 2 oder 3 Halbtöne | 3 |
| `MORDENT` | M L M | D5 C5 D5 | unten 1 oder 2 | 2 |
| `TRILL` (Triller) | M U M U M | D5 E5 D5 E5 D5 | oben 1 oder 2 | 2 |
| `TRILL_UD` (Triller oben + unten) | M U M L M | D5 E5 D5 C#5 D5 | oben 1/2 × unten 1/2 | 4 |

→ 11 Varianten + „kein Ornament“

## Tokens → Zahlen

Jedes Token bekommt eine feste Nummer (ID) = seine Zeile in `vocab.txt` (ab 0 gezählt).
Das Modell rechnet nur mit diesen Nummern.

**Anzahl der Tokens: 142**

| Gruppe | Tokens | Anzahl |
|---|---|---|
| Steuerzeichen | `<pad>` `<bos>` `<eos>` | 3 |
| Pause | `REST` | 1 |
| Ornamente | `ORN_PRALL` `ORN_MORDENT` `ORN_TRILL` `ORN_TRILL_UD` | 4 |
| Tonhöhen | `NOTE_C3` … `NOTE_C7` (4 Oktaven) | 49 |
| Abstand oben | `UP_1` `UP_2` `UP_3` | 3 |
| Abstand unten | `DOWN_1` `DOWN_2` | 2 |
| Dauer | `TIME_50` … `TIME_4000` (alle 50 ms) | 80 |
| **Summe** | | **142** |

---

## Wie aus Audio Vektoren werden

```
Audio  ▕▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▔▕
        [── 85 ms ──]
          [── 85 ms ──]          alle 10 ms ein neuer Block
            [── 85 ms ──]
              …
                 ↓ pro Block: welche Frequenzen wie stark? (FFT)
                 ↓ auf 128 Frequenzbänder zusammenfassen
Vektor  [0.8, 0.7, 0.1, … 128 Zahlen]   ← ein Vektor pro 10 ms
```

- Pro 10 ms entsteht ein Vektor mit 128 Zahlen. Jede Zahl gibt an, wie laut gerade ein Frequenzband ist.
- 2 Sekunden Audio ergeben 200 Vektoren. Das ist die Eingabe für den Encoder.
- Die Anzahl der Vektoren (Audio) und die Anzahl der Tokens (Antwort) hängen nicht zusammen: z. B. 280 Vektoren rein, 11 Tokens raus.

**Konflikt Zeit- vs. Frequenzauflösung:**

| | langer Block | kurzer Block |
|---|---|---|
| Tonhöhe | genau, Halbtöne gut trennbar | ungenau, tiefe Halbtöne verschwimmen |
| Zeit | ungenau, schnelle Triller-Töne verschmieren | genau |

Wir nutzen 85 ms als Kompromiss: Halbtöne sind trennbar, aber Triller-Töne
(25–125 ms) werden etwas verschmiert. Einstellbar in `audio_to_vectors.py` (`N_FFT`, `HOP`).

---

## Erzeugte Daten

### Showcase (`data/showcase`) – zum Anhören und Vorführen

Jede Variante einmal auf D5, 90 BPM, 70 ms pro Triller-Ton, ohne Effekte.

| Datei | Ornament | Töne |
|---|---|---|
| `00000.wav` | `PRALL` oben 1 | D5 D#5 D5 |
| `00001.wav` | `PRALL` oben 2 | D5 E5 D5 |
| `00002.wav` | `PRALL` oben 3 | D5 F5 D5 |
| `00003.wav` | `MORDENT` unten 1 | D5 C#5 D5 |
| `00004.wav` | `MORDENT` unten 2 | D5 C5 D5 |
| `00005.wav` | `TRILL` oben 1 | D5 D#5 D5 D#5 D5 |
| `00006.wav` | `TRILL` oben 2 | D5 E5 D5 E5 D5 |
| `00007.wav` | `TRILL_UD` oben 1, unten 1 | D5 D#5 D5 C#5 D5 |
| `00008.wav` | `TRILL_UD` oben 1, unten 2 | D5 D#5 D5 C5 D5 |
| `00009.wav` | `TRILL_UD` oben 2, unten 1 | D5 E5 D5 C#5 D5 |
| `00010.wav` | `TRILL_UD` oben 2, unten 2 | D5 E5 D5 C5 D5 |

Spektrogramm-Bilder dazu: `data/showcase/features/000xx.png`

### Zufallsdaten (`data/random_test`, 300 Beispiele) – zum Trainieren

Jedes Beispiel: **normale Note · (Pause) · Note mit Ornament · (Pause) · normale Note**

- Ornament: eine der 11 Varianten (alle gleich oft), in 15 % der Fälle keins
- Pausen: je 30 % Wahrscheinlichkeit, 50–400 ms
- Hauptnote G3–E6, Notenlängen aus Tempo 70–160 BPM
- Triller-Töne 25–125 ms, jeder einzeln unterschiedlich lang
- Klang: Musette (2–3 leicht verstimmte Zungen) oder eine Zunge, Klangfarbe und Stimmung zufällig

Nicht im Repo (79 MB), aber exakt reproduzierbar, siehe Befehle unten.

### Augmentation – damit es wie eine Handy-Aufnahme klingt

| Effekt | Stärke | warum |
|---|---|---|
| Hochpass | 80–250 Hz | Handy-Mikros nehmen Bässe schlecht auf |
| Hall | 3 kurze Echos | Raumklang |
| Rauschen | 20–40 dB unter dem Signal | Hintergrundgeräusche |
| Lautstärke | 30–100 % | nah oder fern aufgenommen |

### Prüfung

`check_pitches.py` misst die Tonhöhe jedes Tons im Audio nach: Showcase 100 %, Zufallsdaten 99,8 % korrekt
(die wenigen Abweichungen sind sehr kurze, tiefe Töne, bei denen die Messung an ihre Grenze kommt).

---

## Befehle

Der neue Datengenerator benötigt Rust/Cargo (ab 1.83), aber keine externen Crates und kein Python. Feature-Extraktion benötigt Python und `numpy`; Modell und Training zusätzlich `torch`.

```bash
# Auf einem Compute-Node: genau 5000 Trainings- und 500 Test-WAVs erzeugen
./generate_data.sh -training_data 5000 -test_data 500

# Alternativ vom Projektverzeichnis aus auf dem WebSci-Cluster einreichen
sbatch generate_data_cluster.sh -training_data 5000 -test_data 500

# Bestehende Feature-Extraktion und Training bleiben in Python
python -m pip install -r requirements.txt
python audio_to_vectors.py data/training
python audio_to_vectors.py data/test
python train_seq2seq.py data/training --output models/seq2seq.pt --epochs 30

# Labels gegen synthetisches Audio prüfen (keine Trainingsdaten verändern)
python check_pitches.py data/test

# Ein WAV mit dem gespeicherten Modell in Notations-Tokens transkribieren
python transcribe.py data/showcase/wav/00000.wav --model models/seq2seq.pt
```

`train_seq2seq.py` liest `dataset.jsonl`, stapelt unterschiedlich lange Audio- und Token-Sequenzen zu Batches auf und maskiert nur das hinzugefügte Padding. Es nutzt Teacher Forcing beim Training und greedy decoding (`argmax`) bei der Transkription.

Der Rust-Generator schreibt pro Split `wav/`, `labels.jsonl` und `vocab.txt` nach `data/training` bzw. `data/test`. Die Mengen zählen gelabelte WAV-Dateien, nicht Noten oder Frames. Negative Mengen, fehlende oder doppelte Parameter werden abgelehnt; Null erzeugt einen leeren Split. Bestehende, nichtleere Splits werden nicht überschrieben. `data/showcase` bleibt unverändert. Ausgabeverzeichnisse werden erst nach vollständiger Erzeugung veröffentlicht; Fehler werden nicht als vollständiger Datensatz ausgegeben.

Training und Test verwenden getrennte deterministische Zufallsfolgen (Seeds 42/43). Der Generator hält nur ein Beispiel im Speicher. Testdaten bleiben vom Training und dessen internem Validierungssplit getrennt; `data/test` nicht zur Auswahl des besten Checkpoints verwenden.

### Konservative Ornament-Definitionen des Rust-Generators

M = Hauptnote, U/L = obere/untere Hilfsnote. Alle Muster beginnen auf der Hauptnote und enden auf ihr. Pro 11 Beispielen werden die zehn Varianten und eine unverzierte Note in zufälliger Reihenfolge abgedeckt; kleinere Splits können nicht alle Varianten enthalten.

| Label | Gespieltes Muster | Intervalle in Halbtönen | Varianten |
|---|---|---|---:|
| `PRALL` | M U M | oben 1 oder 2 | 2 |
| `MORDENT` | M L M | unten 1 oder 2 | 2 |
| `TRILL` | M U M U M | oben 1 oder 2 | 2 |
| `TRILL_UD` | M U M L M | oben 1/2 × unten 1/2 | 4 |

`TRILL_UD` ist das projektspezifische kombinierte obere/untere Muster, kein universeller Ornamentname. Der Rust-Generator erzeugt kein `PRALL UP_3`; das bisherige 142-Token-Vokabular bleibt dennoch bytegleich erhalten, damit IDs kompatibel bleiben. Der ältere Python-Generator und der Showcase behalten ihre bisherigen Definitionen. Das Profil ist vollständig für diese zehn Intervallkombinationen, nicht für alle Stile, Starttöne oder beliebig langen Triller.

Grundlage: [MEI-Ornamentdefinitionen](https://music-encoding.org/guidelines/v3/content/cmnornaments.html), [Bulgarische Pralls](https://goldov.com/butterw/tutorial/tutorial.old1/ptrip3.html), [Triller](https://goldov.com/butterw/tutorial/tutorial.old1/trills.html) und [Mordent-Timing](https://goldov.com/butterw/tutorial/tutorial.old1/mordents.html). Chromatische Hilfsnoten sind zulässig; es wird keine beliebige Tonfolge als Ornament etikettiert.

Klang: additive Akkordeon-Synthese bei 24 kHz, Mono, 16-bit PCM; eine oder drei leicht verstimmte Zungen, zufällige Klangfarbe/Stimmung, Balg-Hüllkurve sowie Hochpass, kurze Echos, Rauschen und Aufnahmepegel. Tempo, Tonhöhe, Notendauer und die einzelnen schnellen Ornamenttöne variieren. Labels entstehen aus demselben Notenplan wie das Audio, nicht aus nachträglicher Schätzung.

Das Slurm-Script verwendet die im WebSci-Leitfaden dokumentierte Partition `4090` und reserviert einen Compute-Node mit einer GPU; die Synthese selbst läuft auf der CPU. Nicht auf dem Login-Node große Datensätze erzeugen. Rust/Cargo muss dort verfügbar sein. Ein kompilierter Linux-Binary kann anschließend ohne Rust-Laufzeit verwendet werden. Der RAM-Bedarf ist pro Beispiel begrenzt; WAV-Dateien können bei großen Mengen viele GB belegen.

```bash
cargo test --offline --manifest-path data_generator/Cargo.toml
```

Das Modell steht in `seq2seq_model.py`: zwei kausale Encoder-Blöcke und zwei Decoder-Blöcke, jeweils mit explizit implementierter Multi-Head Attention. Der Encoder darf nur frühere Audio-Frames lesen; der Decoder darf nur frühere Notations-Tokens lesen und liest Encoder-Memory mit Cross-Attention.

`audio_to_vectors.py` verarbeitet derzeit eine vollständige Datei mit zentrierten FFT-Fenstern und einer auf die ganze Datei bezogenen Pegelnormalisierung. Das Modell ist deshalb kausal, aber dieser CLI-Workflow ist noch keine echte Streaming-Transkription.

| Datei | macht |
|---|---|
| `ornaments.py` | Ornamente definieren, Noten → Tokens |
| `synth.py` | Noten → Akkordeon-Audio, Augmentation |
| `make_synthetic_data.py` | Notenblätter auswürfeln, alles zusammen erzeugen |
| `audio_to_vectors.py` | Audio → Vektoren |
| `seq2seq_model.py` | explizites kausales Encoder-Decoder-Transformer-Modell |
| `train_seq2seq.py` | Feature-Datensatz laden, Modell trainieren und Checkpoint speichern |
| `transcribe.py` | WAV → greedy Notations-Tokens mit einem Checkpoint |
| `requirements.txt` | Python-Abhängigkeiten für Modell, Training und Transkription |
| `check_pitches.py` | Kontrolle: passt das Audio zu den Labels? |
| `generate_data.sh` | Rust-Generator mit Trainings-/Testmengen starten |
| `generate_data_cluster.sh` | Datenerzeugung über Slurm einreichen |
| `data_generator/` | dependency-freie Synthese, WAV-Writer und JSONL-Labels in Rust |
