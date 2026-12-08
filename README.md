# Can AI protect the power grid when the grid changes, or when someone lies to it?

*Machine-learning fault protection on the IEEE 123-node feeder: unseen grid layouts and false-data attacks*

[![CI](https://github.com/red-snow/ieee123-ml-fault-protection/actions/workflows/ci.yml/badge.svg)](https://github.com/red-snow/ieee123-ml-fault-protection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%E2%80%933.13-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

> **In one minute.** When a power line breaks or touches something it shouldn't, the grid has a
> fraction of a second to notice, work out where the problem is, and cut power to just that area.
> People hope AI can do this job. This project builds a virtual neighbourhood power network, creates
> 30,000 problems in it, and tests AI in two tough but realistic situations: **after the network
> has been rewired**, and **when a hacker feeds it fake sensor readings**. Standard AI fails in
> both. The project shows why, and gives a fix for each.

**This page has three parts. Read the one that fits you:**

| You are… | Read | Time |
|---|---|---|
| Curious, with no electrical or AI background | [Part 1: The story in plain words](#part-1-the-story-in-plain-words) | 10 min |
| A power or ML engineer | [Part 2: Technical details](#part-2-technical-details) | 15 min |
| Someone who wants to run or reuse the code | [Part 3: Running the code](#part-3-running-the-code) | 5 min |

---

# Part 1: The story in plain words

No background needed. Words in **bold** are explained in the [glossary](#glossary) at the end of
this part.

## 1. The power grid in one minute

Electricity reaches your home much like water reaches your tap. A big **substation** is the
"water tower". From it, power lines branch out street by street like the branches of a tree, until
they reach every house. One of these tree-shaped networks, serving a neighbourhood or a small town,
is called a **feeder**.

## 2. What goes wrong: a "fault"

Sometimes a line touches the ground or another line: a tree branch falls on it, a storm knocks a
pole over, an animal climbs in, or old insulation cracks. Electricians call this a **fault** (a
short circuit). It is like a burst water main: a huge rush of current flows where it shouldn't.
That can start fires, destroy equipment or electrocute someone.

So the grid has automatic safety switches called **circuit breakers**, like the breaker box in your
home but much bigger. When a fault happens, the right breaker must open (**trip**) and cut the
power within a fraction of a second.

## 3. The two mistakes a protection system can make

| Mistake | What happens | Why it is bad |
|---|---|---|
| **Missing a real fault** | Power keeps flowing into the damaged line | Fire, damaged equipment, danger to people |
| **Tripping when nothing is wrong** (a **false trip**) | Thousands of homes lose power for no reason | Hospitals, factories, traffic lights and homes go dark |

A good protection system avoids both, and it must answer three questions:

1. **Is something wrong?** (detection)
2. **What kind of fault is it?** (one wire touching the ground, two wires touching each other, and
   so on)
3. **Where is it?** The feeder is divided into a few areas called **zones**. Knowing the zone means
   only that area loses power, and repair crews go straight to the right place.

It works like a smart fire alarm: one that doesn't just beep, but tells you *which room* is on fire.

## 4. Why this is getting harder

In the past, a feeder's shape never changed, so engineers could set the protection once and leave
it. Today two things are changing:

- **Grid operators reroute power.** Feeders have switches that can be opened and closed remotely,
  like road closures and detours. If a road is closed, traffic reaches a neighbourhood from a
  different direction. In the same way, after switching, a neighbourhood can be fed from the other
  side, or by two paths at once (a **loop**). Each arrangement is a different **layout**.
- **Rooftop solar** means power no longer flows only one way, from the substation outwards.

People hope **artificial intelligence (AI)** can handle this, because it learns from examples
instead of fixed rules. That raises two worries, and this project tests both:

> **Worry 1:** The AI learned from one map of the "roads". Does it still work after a detour it has
> never seen?
>
> **Worry 2:** The AI trusts its sensors. What if a hacker takes over a few of them and makes them
> lie?

## 5. What I did

I couldn't experiment on a real grid (you can't cause 30,000 short circuits in a real town!). So I
used a **virtual copy** of a standard test network that researchers worldwide use, called the
**IEEE 123-node feeder**. It is a realistic model of a neighbourhood power network with 123
connection points. Running it in power-system simulation software, I:

- **Placed 23 virtual sensors** on it: 15 that measure voltage (electrical "pressure") and 8 that
  measure current (electrical "flow"). These are the AI's eyes.
- **Created 5 layouts** by opening and closing switches, including one where power reaches many
  places by two paths at once (a loop).
- **Created 30,000 situations.** In about 4 out of 5, a fault happened somewhere random: any
  location, any type, any severity. The rest were normal but tricky moments that look a bit like a
  fault: a big motor starting, a sudden jump in demand, equipment switching on or off. Every
  situation also had a random amount of electricity use and rooftop solar.
- **Added realistic sensor noise**, because real sensors are never perfectly accurate.
- **Trained three common types of AI** to answer the three questions.

### How I tested fairly

The usual way to test AI is to shuffle all examples together, train on 80 % and test on the other
20 %. But then the AI has already seen every layout during training, which is like taking your
driving test on the exact roads you practised on.

So I also ran a **harder, fairer test**: train the AI on 4 layouts, then test it on the 5th, which
it has never seen. I did this 5 times, once for each layout. That is like taking the driving test
in a new town. (Engineers call it **leave-one-layout-out**.)

## 6. What I found, and how I fixed it

### Good news: "Is something wrong?" and "What kind?" both work

Even on a layout it had never seen, the AI got these right **about 996 and 998 times out of 1,000**.
The tell-tale signs of a fault look the same whatever the layout.

### Problem 1: "Where is it?" breaks after rewiring

| Test | AI picks the right zone |
|---|---|
| Usual test (all layouts mixed together) | 997 out of 1,000: looks perfect |
| Fair test, layout never seen, **average** | about 9 out of 10: **1 in 10 is wrong** |
| Fair test, **hardest layout** (the loop) | fewer than 8 out of 10: **more than 1 in 5 is wrong** |

**Why?** The AI didn't understand the grid. It *memorised patterns* such as "when these particular
sensors light up, the fault is in zone 5". After the rewiring, the fault current reaches zone 5
through a different switch, so different sensors light up, and the AI confidently names the wrong
zone. In one layout it called **446 out of 455** zone-5 faults "zone 2".

It is like a taxi dispatcher who has memorised "ambulances to that neighbourhood always come down
Main Street". When Main Street is closed and they come another way, the dispatcher gets confused.

**My fix: ask simple questions, then use the map.**

1. Instead of one AI looking at everything, each current sensor answers one simple question that
   means the same thing in every layout: **"Is the fault's current flowing through me, and which
   way?"**
2. The grid operator always knows which switches are open and closed (from their control-room
   system, **SCADA**), so we always have an up-to-date map. Using that map, we find the zone that
   best explains all the sensors' answers.

It is like finding a leak in a water network: check which way the water flows in each pipe, then
look at a map of which valves are open. The leak must be where the flows point.

| Fair test, layout never seen | Standard AI | With the fix |
|---|---|---|
| Average | 1 in 10 wrong | **about 1 in 50 wrong** |
| Hardest layout (the loop) | more than 1 in 5 wrong | **about 1 in 15 wrong** |

![Zone accuracy chart](figures/zone_generalisation.svg)

**How to read this chart.** Each group of bars is one layout the AI had never seen (T0 to T4). In
each group, the blue, orange and green bars are the three standard AIs, and the yellow bar, with its
score printed on top, is the fix. Taller is better. The dashed line is the near-perfect score the
standard AI gets in the usual (too easy) test. Look at T1, T2 and T3: the standard AIs drop well
below the line, while the fix stays close to it.

### Problem 2: A hacker can easily make the AI cut power for no reason

I simulated an attacker who has taken over some sensors and plays back recordings of a real fault
during normal operation, trying to make the AI trip a breaker for nothing.

- **Faking a fault is easy.** By taking over just **2 of the 23 sensors** (the ones the AI relies
  on most), the attacker made the AI cut power in **more than 4 out of 10** normal moments.
- **Hiding a real fault is hard.** A real fault shows up on many sensors at once, so even an
  attacker controlling 12 random sensors failed to hide 978 out of 1,000 faults.
- **My first defence failed.** It checked whether each sensor agreed with all the others. But two
  lying sensors back each other up, so it didn't help.

**My fix: a jury instead of a single judge.**

Each sensor gets its *own* small AI that only looks at that sensor. Power is cut only if **more than
4 sensors independently say "fault"**. A real fault is seen by many sensors, so the jury still
convicts. An attacker who controls 4 sensors or fewer can never reach a majority alone.

| Attacker controls the 2 most important sensors | Standard AI | With the "jury" |
|---|---|---|
| Normal moments where power is wrongly cut | **42 out of 100** | **about 1 in 70** |
| Real faults still caught | – | **996 out of 1,000** |

![False trips chart](figures/fdia_false_trips.svg)

**How to read this chart.** Moving right, the attacker controls more sensors. Moving up, more
normal moments end with the power wrongly cut, so lower is better. The orange line (one standard
AI) shoots up as soon as the attacker controls 2 sensors. The blue line is a lenient jury (more than
2 sensors must agree): it holds until the attacker controls 3. The green line is the stricter jury
(more than 4 must agree): it stays near the bottom until the attacker controls more than 4.

**The honest limit:** if the attacker controls *more* sensors than the jury tolerates, the jury
can be fooled too. The design is a trade-off. A stricter jury resists bigger attacks, but might
miss a small fault that only a few sensors can see.

## 7. The test network at a glance

![Map of the test feeder](figures/feeder_map.svg)

**How to read this map.** Each small dot is a connection point (a "bus"), and lines between dots
are power lines. Dot colours show the **five zones** (Z1 to Z5). Power enters from the substation
into zone Z1. Open circles are the 15 voltage sensors; black squares are the 8 current
sensors (with their names, like Sw2). Dashed lines are normally-open switches that can be closed to
reroute power; closing them creates the other layouts.

## 8. What this does and doesn't show

- ✅ Standard AI can look nearly perfect in the usual test and still fail when the grid is
  rewired, so it must be tested on layouts it has never seen.
- ✅ Building basic physics and the grid map into the AI makes it far more reliable.
- ✅ Requiring several independent sensors to agree makes fake-data attacks much harder.
- ⚠️ This is all **computer simulation**. The next step is testing with real protection hardware.
- ⚠️ The simulated hacker is simple: it only replays recordings. A cleverer attacker might do better.

## Glossary

| Term | Meaning |
|---|---|
| **Substation** | Where electricity from the high-voltage network is stepped down and sent out to a neighbourhood |
| **Feeder** | The tree-shaped network of lines that carries power from a substation to homes and businesses |
| **Fault** | A short circuit: a line touching the ground or another line, causing a dangerous surge of current |
| **Circuit breaker / trip** | An automatic switch that cuts the power; "tripping" means it opens |
| **False trip** | Cutting the power when there was no real fault |
| **Relay** | The "brain" that watches the measurements and tells a breaker when to trip |
| **Voltage / current** | Electrical "pressure" and "flow", like water pressure and the flow in a pipe |
| **Sensor** | A device that measures voltage or current many times a second |
| **Zone** | One section of the feeder that can be switched off on its own |
| **Layout (topology)** | Which switches are open or closed, which decides the paths power takes |
| **Loop** | A layout in which power can reach a place by two different paths |
| **SCADA** | The control-room system that tells grid operators which switches are open or closed |
| **AI / machine-learning model** | A program that learns to make decisions from many examples instead of hand-written rules |
| **Training / testing** | Teaching the AI with examples, then checking it on examples it hasn't seen |
| **False data injection** | An attack in which a hacker makes sensors report fake readings |
| **IEEE 123-node feeder** | A standard, publicly available model of a distribution network that researchers use for testing |

---

# Part 2: Technical details

Machine-learning fault detection, fault-type classification and fault-zone localisation on the
IEEE 123-node distribution test feeder (OpenDSS), evaluated in the two settings that matter for
adaptive protection:

1. **Unseen topologies.** Every model is tested leave-one-topology-out (LOTO): trained on four
   switching configurations and tested on the fifth.
2. **False data injection (FDIA).** An attacker controlling k of 23 measurement streams replays
   recorded data to mask a real fault or spoof a fake one.

## Results at a glance

| Question | Standard ML (best of 3 models) | This repo |
|---|---|---|
| Is there a fault? (unseen layout, mean of 5) | 99.6 % accuracy | – |
| What type of fault? (unseen layout, mean) | 99.8 % accuracy | – |
| Which zone? (layouts mixed, random 80/20 split) | 99.7 % | – |
| **Which zone? (unseen layout, mean / worst)** | **90.1 % / 77.6 %** | **97.9 % / 93.2 %** (topology-aware) |
| **False trips when an attacker controls the 3 most relied-on sensors** | **51.3 %** | **2.9 %** (resilient vote, trip needs > 4 sensors) |

- **Zone localisation is the weak spot of black-box ML.** It looks almost perfect on the random
  split, but on the looped layout it drops to 65–78 % for all three model types. A
  **topology-aware model** that takes the switch states from SCADA instead of memorising a layout
  reaches 97.9 % on average and ≥ 98.9 % on every radial layout.
- **A single ML detector is easy to spoof.** Replaying a recorded fault on 2 targeted sensors
  causes false trips 42 % of the time. **f-resilient voting**, modelled on W-MSR from cyber-secure
  microgrid control, cuts that to 1.4 % while still detecting 99.6 % of real faults.

All numbers come from `results/*.csv` and are reproduced bit-for-bit by `ieee123fp all`.

## Study design

**Grid.** IEEE 123-node test feeder, 4.16 kV, built from EPRI's OpenDSS model. The source strength
is set to 200 MVA (three-phase short circuit), which gives realistic fault currents. Voltage
regulators act in the pre-event power flow; their taps are frozen for the post-event solution.

**Five layouts** (all keep every bus energised; checked in `tests/`):

| Layout | Switching | What changes |
|---|---|---|
| T0 | standard IEEE configuration | – |
| T1 | close tie Sw7, open Sw5 | zone Z5 is fed from the Z2 side |
| T2 | close tie Sw7, open Sw3 | zone Z2 is fed backwards through Z5 |
| T3 | close tie Sw7 | the feeder becomes a **loop** (two paths to many buses) |
| T4 | close single-phase tie Sw8, open L93 | bus 94 is fed from bus 54 |

**Sensors (the same hardware in every layout).** 15 three-phase voltage sensors on buses and 8
three-phase current sensors on lines, like micro-PMUs or numerical relays. Readings get 0.5 %
magnitude noise and 0.2° angle noise (1σ).

**Events (30,000 samples, 6,000 per layout).** Each sample randomises:
- load level (40–120 %, ±10 % per load);
- PV (0–60 % of load, at 1–5 three-phase sites, in 70 % of samples);
- the state of the 600 kvar capacitor C83.

Then one event happens:
- **Normal (20 %):** a load swing, capacitor switching or a large motor start, chosen to be
  "fault-like" so they make a hard negative class.
- **Faults (80 %):** SLG, LL, LLG or LLL at any 4.16 kV bus and on any available phases. Ground
  faults use 0.05–40 Ω and phase faults 0.01–3 Ω (log-uniform).

**Features (208).** Post-event phasors (magnitude, angle deviation), the change in current
magnitude from pre-event, and sequence quantities (|V0|/|V1|, |V2|/|V1|, |I0|, |I2|).

**Zones.** Five fixed geographic sections bounded by Sw2–Sw5, like a utility's protection map
(see the [feeder map](#7-the-test-network-at-a-glance)).

## Result 1: detection and fault type generalise; zone does not

Accuracy (%), 3 models, random 80/20 split vs. LOTO (mean and worst of 5 held-out layouts):

| Task | Model | Random split | LOTO mean | LOTO worst |
|---|---|---|---|---|
| Detection | Random forest | 99.8 | 99.6 | 99.2 |
| Detection | Gradient boosting | 99.9 | 99.4 | 98.1 |
| Detection | MLP | 99.5 | 96.2 | 90.9 |
| Fault type | Random forest | 99.6 | 99.7 | 99.5 |
| Fault type | Gradient boosting | 99.8 | 99.8 | 99.8 |
| Fault type | MLP | 99.7 | 99.7 | 99.4 |
| **Zone** | Random forest | 99.5 | **87.7** | **65.4** |
| **Zone** | Gradient boosting | 99.7 | **90.1** | **77.6** |
| **Zone** | MLP | 98.5 | **87.0** | **65.6** |

- Fault type comes from the pattern across phases, which looks the same in every layout, so it
  transfers.
- On unseen layouts the MLP raises more false alarms: security (share of normal events not
  tripped) drops to 83.4 %, against 99.5 % on the random split.
- Fault resistance matters only a little at this noise level. Gradient boosting detects 100 % of
  ground faults below 5 Ω and 99.0 % at 20–40 Ω.

**Why zone fails.** In T1, faults in Z5 now draw current through Z2's switch, and the model calls
446 of 455 of them "Z2". It has memorised *which sensors light up* for each zone, and
reconfiguration changes exactly that. Adding the switch states as extra inputs does not help
(90.1 % → 90.1 % on T1; 80.8 % → 75.4 % on the loop, measured during development), because the
held-out switch combination is still out of distribution.

## Result 2: topology-aware zone localisation

`TopologyAwareZoneLocator` (`src/ieee123fp/models/topology_aware.py`) splits the problem in two
(see the [zone chart](#problem-1-where-is-it-breaks-after-rewiring)):

1. **A shared per-sensor classifier answers a layout-invariant local question:** is fault current
   flowing through this sensor, and which way (forward / backward / none)? Its four inputs are the
   sensor's incremental current projected onto the substation's incremental current,
   `proj_k = Σ_p ΔI_k,p · conj(ΔI_ref,p) / Σ_p |ΔI_ref,p|²` (Re, Im, |·|), plus its largest phase
   change relative to the largest on the feeder. This is the polarising idea of a directional relay.
2. **The current grid graph decodes the answers into a zone.** From the SCADA switch states, every
   bus gets a path signature: which current sensors lie on the path(s) from the substation and in
   which direction (`grid.path_signatures`). Each bus gets the log-likelihood of the sensors'
   direction probabilities under its signature; bus posteriors are summed per zone.

```mermaid
flowchart LR
    M["8 current sensors<br/>incremental phasors ΔI"] --> P["projection on substation ΔI<br/>(4 layout-free features per sensor)"]
    P --> C["shared per-sensor classifier<br/>P(backward / none / forward)"]
    S["SCADA switch states"] --> G["feeder graph of the<br/>current layout"]
    G --> SIG["path signature per bus<br/>(which sensors, which way)"]
    C --> L["log-likelihood of a fault<br/>at every bus"]
    SIG --> L
    L --> Z["sum per zone → Z1…Z5"]
```

Two physics facts are added as training data, because they never appear in the training layouts:

- **Direction symmetry.** A sensor read backwards sees every current rotated 180°, so the
  projection changes sign and the label flips. Without this, sensors that never carried reversed
  current in training (Sw4, Sw5) cannot recognise it in the loop.
- **Current division.** In a loop, fault current splits over two paths, so an on-path sensor may
  carry only part of it. On-path rows are scaled by a random factor in [0.05, 1], labels unchanged.

LOTO zone accuracy: **T0 99.3 %, T1 99.1 %, T2 98.9 %, T3 (loop) 93.2 %, T4 99.0 %**, against
99.9 / 90.1 / 83.5 / 77.6 / 99.6 % for the best black-box model.

**What did not work (kept for honesty).** Loop (T3) accuracy of each variant, measured during
development on the same 30,000 events in an earlier row order:

| Variant | Loop zone accuracy |
|---|---|
| Path membership only (no direction) | 53.6 % |
| + direction, with raw magnitudes/angles as inputs | 69.6 % |
| + direction symmetry augmentation | 74.6 % |
| Direction as angle ratio per phase (blew up on un-faulted phases) | 35.3 % |
| Projection features without current-division augmentation | 25.3 % |
| **Projection features + both augmentations (final)** | **93.3 % (93.2 % in the final run)** |

In the same development run, a plain physics rule on the projection (sign if |projection| > 0.05)
got 97.9 % of per-sensor directions right in the loop. Models fed raw readings did *worse* than that
rule, because they latch onto layout-specific patterns. Keeping the inputs physical is what makes
the model transfer.

## Result 3: false-data injection

**Threat model** (`src/ieee123fp/attacks.py`). The attacker controls k of the 23 sensor streams
and replays real recorded data:
- **masking:** during a real fault, report pre-fault readings, to hide the fault;
- **spoofing:** during normal operation, replay readings recorded during a fault in the same
  layout, to cause a false trip.

A *random* attacker picks k sensors at random; a *targeted* attacker picks the k sensors with the
highest summed random-forest feature importance (it is assumed to know the model).

**Findings** (`results/fdia.csv`, gradient-boosting detector trained on all sensors):
- **Masking is hard.** Even with 12 random sensors compromised, 97.8 % of faults are still detected.
- **Spoofing is easy.** With 2 targeted sensors, 42 % of normal events trip. With 3, 51 %.
- **A consistency check failed.** It predicted each sensor from all the others (ExtraTrees) and
  repaired inconsistent ones. Two or more compromised sensors back each other up, and it flags
  8.3 % of clean events.

**Defence that works: f-resilient voting** (`ResilientVote` in `src/ieee123fp/models/defences.py`).
Each sensor gets its own detector that sees only its own features, with a threshold set like a
relay to fire on at most 1 % of normal calibration events. The breaker trips only if more than f
sensors fire. An attacker controlling ≤ f sensors cannot cause a trip alone; to mask a fault, it
must be visible to fewer than 2f + 1 honest sensors. This is the "discard up to f extreme
neighbours" logic of W-MSR, used for cyber-secure distributed control of microgrids. (The false-trip
curves are in the [chart in Part 1](#problem-2-a-hacker-can-easily-make-the-ai-cut-power-for-no-reason).)

| Targeted sensors k | Single detector: false trips | Vote f = 3 | Vote f = 4 |
|---|---|---|---|
| 0 (no attack) | 0.2 % | 0.4 % | 0.2 % |
| 2 | 42.4 % | 3.2 % | 1.4 % |
| 3 | 51.3 % | 12.5 % | 2.9 % |
| 4 | 73.0 % | 98.0 % | 11.7 % |

Dependability with vote f = 4: 99.7 % with no attack (99.98 % for the single detector). f trades
security against more compromised sensors for sensitivity to faults that only a few sensors can
see. Once the attacker controls more than f sensors, voting gives no protection.

## Limitations

- **Phasor snapshots, not waveforms.** OpenDSS steady-state fault studies stand in for what a relay
  sees one or two cycles after fault inception. No transients, CT saturation or decaying DC offset.
- **PV is simplified.** It is modelled as constant-power generators that switch to constant
  impedance below 0.5 pu. Real grid-following inverters limit fault current to about 1.1–1.5 pu and
  have their own control dynamics, which reduces fault-current contribution and makes detection harder.
- **Sensors are idealised.** Perfect time synchronisation and fixed placement.
- **Simple attacker.** Replay only; no optimisation-based stealthy attacks.
- **Simulation only.** Results need hardware-in-the-loop validation (e.g. OPAL-RT with real relays
  and IEC 61850 GOOSE/Sampled Values traffic).

## Next steps

- Electromagnetic-transient data (PSCAD/EMTP or OPAL-RT) and time-series models on raw waveforms.
- Current-limited inverter models and higher PV penetration.
- Protocol-level attacks: GOOSE/SV spoofing on an IEC 61850 testbed.
- A compact on-device model on embedded hardware (e.g. NVIDIA Jetson with TensorRT) and its
  decision latency.
- Graph neural networks with the physics-informed inputs used here.

---

# Part 3: Running the code

## Quick start

```bash
git clone https://github.com/red-snow/ieee123-ml-fault-protection.git
cd ieee123-ml-fault-protection
pip install -e ".[dev]"          # installs the `ieee123fp` command
```

```bash
ieee123fp fetch                  # download the IEEE 123-node OpenDSS model (pinned, SHA-256 checked)
ieee123fp all --quick            # ~1 min smoke run on 1,000 events; writes only under data/quick/
ieee123fp all                    # the full study: 30,000 events, ~7 min on 4 cores (~20 min on 2)
pytest -m "not slow"             # fast checks (~2 s); plain `pytest` adds the end-to-end smoke test (~1 min)
```

Each stage can also run on its own; every command accepts `--data`, `--results` and `--figures`
to point it somewhere else:

| Command | What it does | Writes | Time (4 cores) |
|---|---|---|---|
| `ieee123fp fetch` | download the feeder model | `feeder/` | seconds |
| `ieee123fp generate` | simulate 5 layouts × 6,000 events | `data/raw_phasors.npz`, `data/raw_phasors_meta.csv` (~60 MB, not committed) | ~30 s |
| `ieee123fp benchmark` | black-box detection / type / zone, random split vs LOTO | `results/metrics.csv`, `summary.json` | ~4.5 min |
| `ieee123fp zone` | topology-aware zone localisation, LOTO | `results/metrics_topology_aware.csv`, `topology_aware_sensor_acc.json` | ~15 s |
| `ieee123fp fdia` | false-data-injection study and defences | `results/fdia*.csv`, `fdia_sensor_ranking.json` | ~1.5 min |
| `ieee123fp figures` | SVG figures from saved results (no retraining) | `figures/*.svg` | seconds |

`bash run_all.sh` is kept as a shortcut for `ieee123fp all` and works without installing the package.

## Architecture

The code is an installable package, `ieee123fp`, in strict layers: each module only imports from
the ones above it, so the grid model knows nothing about ML and the models know nothing about
file paths.

```mermaid
flowchart TB
    subgraph core["Physics and data"]
        config["config<br/>paths, sensors, constants"] --> grid["grid<br/>layouts · OpenDSS · graph · zones · path signatures"]
        grid --> sim["simulation<br/>operating points + events"]
        sim --> dataset["dataset<br/>parallel generation · load"]
        features["features<br/>noise · 208 features"] --> dataset
    end
    subgraph ml["Models (reusable, sklearn-style fit / predict)"]
        baselines["baselines<br/>RF · HGB · MLP"]
        topo["topology_aware<br/>TopologyAwareZoneLocator"]
        def["defences<br/>ResilientVote · ConsistencyCheck"]
        scheme["scheme<br/>ProtectionScheme"]
        topo --> scheme
        def --> scheme
    end
    attacks["attacks<br/>replay FDI"]
    subgraph exp["Experiments → results/"]
        bench["benchmark"]
        zone["zone_loto"]
        fdia["fdia"]
    end
    grid --> topo
    dataset --> exp
    baselines --> bench
    topo --> zone
    def --> fdia
    attacks --> fdia
    exp --> figures["figures → figures/"]
    cli["cli: ieee123fp &lt;command&gt;"] -.-> exp
    cli -.-> figures
    cli -.-> dataset
```

```
src/ieee123fp/
├── config.py            paths (Paths.default / Paths.quick), sensor lists, event and noise constants
├── grid.py              Topology dataclass + the 5 layouts, compile_feeder, feeder_graph,
│                        compute_zones, path_signatures (one graph builder shared by everything)
├── simulation.py        Simulator: random operating point → pre-event / post-event phasors
├── features.py          measurement noise, 208-feature vector, per-sensor column map
├── dataset.py           seeded parallel generation; load() → Dataset(X, meta, ph)
├── feeder.py            download of the pinned OpenDSS model with SHA-256 checks
├── attacks.py           replay masking / spoofing, random vs targeted attacker
├── models/
│   ├── baselines.py     black-box model zoo + dependability / security metrics
│   ├── topology_aware.py  local direction features + TopologyAwareZoneLocator
│   ├── defences.py      ResilientVote (works), ConsistencyCheck (does not; kept for the record)
│   └── scheme.py        ProtectionScheme: secure trip → fault type → zone for the live layout
├── experiments/
│   ├── benchmark.py     Result 1: random split vs leave-one-topology-out
│   ├── zone_loto.py     Result 2: topology-aware zone localisation
│   └── fdia.py          Result 3: false-data injection and defences
├── figures.py           README figures from saved results
└── cli.py               `ieee123fp` command (also `python -m ieee123fp`)
tests/                   unit + OpenDSS checks (test_units, test_grid), and an end-to-end smoke run (`-m slow`)
feeder/                  fetch_feeder.sh (wrapper); downloaded model files are not committed
results/  figures/       committed outputs of the full run
```

Design decisions:

- **Topology is data, not strings.** A layout is a `Topology(name, close={...}, open=(...))`.
  The OpenDSS commands, the set of opened lines and the graph all derive from it, so adding a
  layout is one line.
- **One graph builder.** The zone map, the path signatures and the feeder figure all come from
  `grid.feeder_graph`, so they cannot disagree.
- **Models are separated from experiments.** `TopologyAwareZoneLocator`, `ResilientVote` and
  `ProtectionScheme` are plain `fit` / `predict` objects that can be reused outside the study; the
  experiment modules only wire data splits to models and write results.
- **Deterministic by construction.** Simulation seeds depend only on (layout, chunk), never on the
  number of worker processes; noise, splits and models use fixed seeds.
- **Smoke runs never touch committed results.** `--quick` writes under `data/quick/` (git-ignored).

## Using it as a library

```python
from ieee123fp.dataset import load
from ieee123fp.models import ProtectionScheme, TopologyAwareZoneLocator

ds = load()                                   # 30,000 events: ds.X (n, 208), ds.meta, ds.ph (phasors)

# End-to-end scheme: f-resilient trip decision, fault type, zone for the layout the grid is in now.
# (Fitted on every event here, so the decisions below are in-sample: an illustration, not a result.)
scheme = ProtectionScheme(f=4).fit(ds)
loop = ds.subset((ds.meta.topo == "T3_loop").values)
scheme.decide(loop.X[:5], {k: v[:5] for k, v in loop.ph.items()}, topo="T3_loop")
#    votes   trip ftype  zone  zone_conf
# 0     23   True    LL    Z2        1.0
# 1     23   True   LLL    Z4        1.0
# 2      0  False  NONE  NONE        NaN
# ...

# The zone locator on its own, trained on four layouts and decoded on the unseen fifth
faults = ds.faults()
train, test = (faults.subset((faults.meta.topo != "T3_loop").values),
               faults.subset((faults.meta.topo == "T3_loop").values))
loc = TopologyAwareZoneLocator().fit(train.X, train.ph, train.meta.topo.values, train.meta.bus.values)
(loc.predict(test.X, test.ph, topo="T3_loop") == test.meta.zone.values).mean()   # 0.932
```

## Extending the study

- **A new layout:** add a `Topology(...)` to `_LAYOUTS` in `grid.py`, run `pytest` (it checks that
  every layout converges and energises every bus), then `ieee123fp all`. LOTO loops pick it up.
- **Different sensors:** edit `V_SENSORS` / `I_SENSORS` in `config.py`. Feature columns, attacks and
  the per-sensor voters follow automatically. Regenerate the data.
- **A new black-box model:** add a factory to `model_zoo()` in `models/baselines.py` and a label to
  `MODEL_LABELS`; the benchmark and the zone figure include it.
- **Different noise or event mix:** `config.py` (`NOISE_*`, `CLASS_WEIGHTS`, `RF_RANGE`).

## Reproducibility

- The feeder model is downloaded from a pinned commit and every file is SHA-256 checked.
- `ieee123fp all` reproduces every committed file in `results/` exactly (only the `secs` timing
  column of `metrics.csv` differs), checked with the pinned `scikit-learn==1.9.1` and
  `opendssdirect.py==0.9.4` on Python 3.13.
- The raw dataset (`data/`, ~60 MB) is not committed; `ieee123fp generate` recreates it exactly.
- CI (`.github/workflows/ci.yml`) runs lint, the fast tests and the end-to-end smoke test on every push.

---

## Author

**Farman Ullah Khan**: MS Computer Engineering (COMSATS University Islamabad), certified ethical
hacker and penetration tester, embedded AI engineer. My MS thesis is on subject-independent deep
learning for physiological time series. The leave-one-subject-out testing used there is the reason
this project tests leave-one-*topology*-out.

Feeder model: IEEE PES Distribution Test Feeders / EPRI OpenDSS (BSD licence).
Code: MIT licence.
