# Weather simulations for the scheduler: what to build and from what

For whoever writes the scheduler's weather generator (`~/sch`, see `~/tmp/perek-scheduler.md`,
"Planning a month with weather scenarios"). The planner solves a month (or a year) once per
weather scenario, a couple of dozen of them, and from that gets for each OB how often it lands
on tonight and how often it never completes. So the scenarios must have the Ondřejov weather's
statistics right - above all the **series of good and bad nights** (they break cadence and
phase coverage) and how the usable time comes **within a night**.

The measured statistics and how they were made: `docs/sky-statistics.md`, pages
https://hog.asu.cas.cz/makak/sky/ and https://hog.asu.cas.cz/makak/sky/d50/.

## Input: the measured history, step by step

`makakdb sky --export` writes every 5-minute step of the dark time (Sun below −12° at
Ondřejov) with where its sky comes from and the probabilities of the three categories:

```
zeus:~/proc/sky/export/ondrejov-d50-steps.txt.gz     2016-01 .. 2026-12, D50 converted by Makak
zeus:~/proc/sky/export/ondrejov-makak-steps.txt.gz   2022-09 .. 2026-10, Makak alone
```

```
# jd_start night src p_clear p_good p_cloudy
2460326.270833 2024-01-16 W 1.000 0.000 0.000
2460326.274306 2024-01-16 S 0.120 0.040 0.840
2460326.277778 2024-01-16 U nan nan nan
```

- `jd_start`: the step's start, JD UTC; steps are 5 min (0.0034722 d); only dark steps are listed.
- `night`: the date of the night's evening (the night starts at noon UT).
- `src`: `W` watched (frames were taken), `S` closed and estimated from the cloud sensor,
  `U` unknown (no frames, no sensor).
- `p_clear p_good p_cloudy`: sum to 1.
  - **clear**: Makak's zero point scatters ≤ 0.02 mag over ~2.5 min: photometric.
  - **good**: ≤ 0.05 mag: usable, thin or passing cloud, not for precise photometry.
  - **cloudy**: worse, or nothing solved.
  - For `W` steps of the D50 file the values are D50's seen/unsolved converted by the shares Makak
    saw on common steps per calendar month (so a watched D50 step is e.g. 0.70/0.14/0.16, not 1/0/0).
  - For `S` steps they are the sensor's calibrated probabilities: **right on average, not step by
    step**. Drawing each step independently would chop the night into 5-min confetti - see below.

Use the **D50 file** (10 years). The Makak file is shorter but has sharp 0/1 categories on
watched steps; use it to check within-night structure.

### Known faults of the history

- **2018-08 .. 2019-06**: no cloud sensor; only watched time is known, the rest `U`. Leave out
  nights with more than 20% `U` (these, and nights before 2016-01-08).
- **Before 2019** the sensor is an older one; its estimates are coarser.
- **2019**: 23% of D50 frames failed astrometry (a fault), so 2019 looks a bit worse.
- The conversion is per calendar month: single years are smoothed, the season holds.
- Operations losses (late opening, early close, whole nights not switched on) are **not** in the
  weather: closed time is filled in from the sensor. That is what we want - the weather the sky
  gave, not what the telescope used.

## Targets the simulations must reproduce

A night is **good at limit L** when at least L of its dark time is usable (clear+good). From
the D50 history (2016-2026, 3618 nights), at L = 50%:

| season | P(good) | P(g \| g) | P(g \| b) | good series mean | bad series mean | bad series ≥ 7 nights |
|---|---|---|---|---|---|---|
| DJF | 28% | 53% | 18% | 2.0 | 5.1 | 25% |
| MAM | 57% | 70% | 41% | 3.1 | 2.4 | 6% |
| JJA | 58% | 67% | 43% | 2.7 | 2.3 | 3% |
| SON | 43% | 61% | 27% | 2.4 | 3.8 | 11% |
| all | 47% | 65% | 30% | 2.6 | 3.2 | 10% |

(The tables for L = 25% and 75% and the full series-length distributions are in the page's
text output, `zeus:~/proc/sky/d50.log`.)

Usable (clear+good) hours in the average month, D50 / Makak:

| Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 110 / 96 | 107 / 90 | 130 / 139 | 111 / 111 | 94 / 88 | 67 / 64 | 62 / 56 | 107 / 105 | 144 / 133 | 109 / 106 | 110 / 97 | 80 / 65 |

Share clear among usable time: Dec-Feb ~75-85%, Jun-Jul ~50%.

Validation: generate ~200 years, run the same statistics, compare with the tables above:
P(good) and the conditional probabilities within a few per cent, series-length distributions,
monthly usable hours, and the within-night run lengths of usable time (from the Makak file).

## Recommended method: block bootstrap of real nights

Do not model the weather; resample it. The statistics then come out right by themselves,
including what nobody thought to model.

1. **Night library.** From the export, per night: its steps on a normalised time axis (0 at the
   start of the dark time, 1 at its end) with p for each step; its fraction usable (expected);
   its class (good / bad at L = 50%). Leave out nights with > 20% `U`; fill short `U` runs
   inside a kept night with the neighbouring values.
2. **Drawing the steps of a historical night.** Draw categories **per run, not per step**:
   - a `W` run (watched, from the D50 file): one uniform u per contiguous run of steps whose p
     changes little (or per 30 min), category = where u falls in the cumulative p;
   - an `S` run (sensor): one u per contiguous `S` run of the night.
   This keeps a cloudy hour a cloudy hour. (With the Makak file, `W` steps are already 0/1.)
3. **Season.** For a target night with date d, candidates are historical nights within ±15 days
   of the same day of the year, from any year (excluding the target's own year when validating).
4. **Persistence.** Take **blocks of consecutive historical nights**: start at a candidate
   night, copy it and the nights after it, block length geometric with mean ~7 nights. At a
   block's end start a new block from a candidate whose *previous* night has the same class as
   the last simulated night, so P(good | yesterday) holds across the seams. A block also stops
   at a gap (a night left out).
5. **Mapping a night onto the target date.** Stretch or shrink the historical night's normalised
   axis onto the target night's dark time (Sun < −12° at Ondřejov, 49.9091 N, 14.7819 E, 530 m).
   Seasonal window ±15 days keeps the stretch small.
6. **Several telescopes on the site** (D50, SBT, Makak, the 2 m) get **the same scenario**.
   A telescope that needs a different sun limit (e.g. −10° for Makak, nautical for the 2 m)
   should be given the steps it has; the export covers −12° only (ask for another export if
   needed: `SUN_ALT` in makakdb).
7. **Seeds**: each scenario from its own seed, so a plan can be re-run on the same weather.

Simpler alternative, for comparison or a first version: a two-state Markov chain per season on
the night class (P(g|g), P(g|b) from the table), each night's within-night profile drawn from the
library of that class and season. It reproduces P(good) and the one-step persistence but
**underestimates long bad series** (winter bad series ≥ 7 nights: 25% measured); check it
against the series-length distribution before relying on it.

### Conditioning (later)

For a plan starting tomorrow, the first night's class can be taken from what tonight was (the
same seam rule as above), and later from a forecast (e.g. P(good) for the next 1-3 nights
replacing the climatological one). Not needed for the first version.

## Output

Per scenario, the dark time as **windows** and on request **slices**:

```json
{"site": "Ondrejov", "sun_alt": -12, "start": "2027-01-01", "days": 31, "seed": 17,
 "method": "block-bootstrap D50 2016-2026",
 "nights": [
   {"night": "2027-01-01", "dark": ["2027-01-01T16:40:00Z", "2027-01-02T05:10:00Z"],
    "usable": 0.62, "class": "good",
    "windows": [["2027-01-01T16:40:00Z", "2027-01-01T21:15:00Z", "clear"],
                ["2027-01-01T21:15:00Z", "2027-01-01T22:00:00Z", "good"],
                ["2027-01-02T01:30:00Z", "2027-01-02T05:10:00Z", "clear"]],
    "source": ["2019-12-28", "D50"]}
 ]}
```

- `windows`: maximal runs of clear or good (cloudy is what is not listed), UTC.
- A helper `slices(scenario, t0, t1, length)` gives for each slice the fraction of it that is
  clear and good: the 1-hour slices of the month plan and the 1-minute slices of a night both
  come from the same scenario. A slice's capacity is its usable fraction × its length.
- `source`: the historical night it came from, for checking.
- The validation report (the tables above, measured vs simulated) written next to the scenarios.

Until the scheduler tells "photometric" from "any" targets, clear and good can both count as
usable; keep them apart in the output anyway.

## Where the code should live

In the scheduler's repository (`~/sch`), as a module with no database dependency: it reads only
the export file. A new export is a single command on hog:

```
cd ~/asarina && python3 -m asarina.pipeline.makakdb sky --source D50 --since 2016-01-08 \
    --export ~/proc/sky/export/ondrejov-d50-steps.txt.gz
```

Questions about the data: the sky-statistics thread (`docs/sky-statistics.md`).
