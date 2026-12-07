"""Turn a drum recording into a score the UR3e can play.

    recording.wav -> hit times -> one fixed-width snippet per hit
                  -> closest note in a database of labelled hits
                  -> [(note name, seconds since previous hit), ...]

The score has the same format as MY_SCORE in send_trajectory.py, so you can
play it back with:

    python scripts/audio_to_score.py transcribe recording.wav --db notes_db -o score.json
    python scripts/send_trajectory.py --score score.json

Note database
-------------
A folder with one sub-folder per note, named after the note in NOTES
(send_trajectory.py). Each .wav in it holds one or more hits of that note,
e.g. the robot playing r0_v0 ten times. record_notes.py records the whole
database by having the robot play every note:

    notes_db/
        r0_v0/take1.wav
        r0_v1/take1.wav
        ...

Every hit found in r0_v0/*.wav becomes an example of r0_v0. Record the
database with the same mic, placement and gain as the performances you want to
transcribe: loudness is how velocities are told apart. Several takes per note
make matching more reliable. To see how well the notes can be told apart:

    python scripts/audio_to_score.py check-db notes_db
"""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt, stft
from scipy.spatial.distance import cdist

# Everything is analysed at this rate (record.py records at 44.1 kHz). Files at
# other rates are resampled on load so database and recordings stay comparable.
SAMPLE_RATE = 44100

# Snippet window around each hit, in seconds. It is mostly *after* the hit: a
# drum note starts at the hit and then decays, so a centred window would spend
# half its length on silence or on the previous note's tail. Keep PRE + POST
# under the closest hit spacing you expect (detect_hits() keeps hits >= ~116 ms
# apart), or snippets in fast passages pick up the start of the next note.
PRE = 0.010
POST = 0.080


# ---------------------------------------------------------------------------
# Audio -> hit times -> snippets
# ---------------------------------------------------------------------------

def load_wav(path):
    """Read a .wav as mono float64 in [-1, 1], resampled to SAMPLE_RATE."""
    fs, x = wavfile.read(path)
    if x.dtype == np.uint8:
        x = (x.astype(np.float64) - 128) / 128
    elif np.issubdtype(x.dtype, np.integer):
        x = x / -float(np.iinfo(x.dtype).min)
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if fs != SAMPLE_RATE:
        g = np.gcd(fs, SAMPLE_RATE)
        x = resample_poly(x, SAMPLE_RATE // g, fs // g)
    return x


def detect_hits(x, fs=SAMPLE_RATE, band=(950, 1050), nperseg=1024, height=0.5, distance=10):
    """Times (s) of the drum hits in x.

    This is the detector from stft_test.py (audio_detection branch) as a
    function, with the same defaults: peaks of the mean STFT magnitude in
    `band` Hz that reach `height` x the loudest peak and are at least
    `distance` STFT frames apart (10 frames ~ 116 ms at 44.1 kHz). The times
    are on the STFT frame grid, so only good to ~12 ms; see refine_hits().

    The threshold is relative to the loudest hit, so hits less than `height`
    as loud (in that band) as the loudest one are dropped. Lower `height` if
    soft strokes go missing.
    """
    freqs, times, Z = stft(x, fs=fs, nperseg=nperseg)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    band_energy = np.abs(Z[in_band]).mean(axis=0)
    peaks, _ = find_peaks(band_energy, height=band_energy.max() * height, distance=distance)
    return times[peaks]


def refine_hits(x, times, fs=SAMPLE_RATE, search=0.015, smooth=0.002, highpass=2000.0):
    """Snap each hit time to the stick attack, within +/- `search` s.

    The attack is the loudest point of x after a `highpass` Hz high-pass
    filter (`smooth`-second moving average of the energy). It falls at the
    same point of every stroke, so snapping to it lines all snippets up the
    same way and gives the score ~1 ms timing instead of the STFT's ~12 ms
    grid. The high-pass matters: a drum's low modes ring for a long time, so
    right after a loud note its tail can be louder than a soft new hit, but
    the new hit's attack still dominates the high frequencies.
    """
    sos = butter(2, highpass, "highpass", fs=fs, output="sos")
    hp = sosfiltfilt(sos, x)  # zero-phase, so the peak isn't shifted in time
    env = uniform_filter1d(hp * hp, size=max(1, int(smooth * fs)))
    w = int(search * fs)
    refined = []
    for t in times:
        c = min(int(round(t * fs)), len(x) - 1)
        lo, hi = max(0, c - w), min(len(x), c + w + 1)
        refined.append((lo + np.argmax(env[lo:hi])) / fs)
    return np.array(refined, dtype=float)


def extract_snippets(x, times, fs=SAMPLE_RATE, pre=PRE, post=POST):
    """One row per hit: x[t - pre : t + post], zero-padded past the ends of x."""
    n_pre, n_post = int(round(pre * fs)), int(round(post * fs))
    padded = np.pad(x, (n_pre, n_post))
    starts = np.clip(np.round(np.asarray(times) * fs).astype(int), 0, len(x) - 1)
    # padded[s] is x[s - n_pre], so padded[s : s + n_pre + n_post] is the window.
    return padded[starts[:, None] + np.arange(n_pre + n_post)]


# ---------------------------------------------------------------------------
# Snippets -> features
# ---------------------------------------------------------------------------

def _band_matrix(fs, nfft, n_bands, fmin, fmax):
    """(n_bands, nfft // 2 + 1) matrix that averages FFT bins into log-spaced bands."""
    bin_freqs = np.fft.rfftfreq(nfft, 1 / fs)
    edges = np.geomspace(fmin, min(fmax, fs / 2), n_bands + 1)
    M = np.zeros((n_bands, len(bin_freqs)))
    for b, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        in_band = (bin_freqs >= lo) & (bin_freqs < hi)
        if not in_band.any():  # low bands can be narrower than one FFT bin
            in_band[np.argmin(np.abs(bin_freqs - np.sqrt(lo * hi)))] = True
        M[b, in_band] = 1 / in_band.sum()
    return M


def snippet_features(snippets, fs=SAMPLE_RATE, frame=0.020, hop=0.010,
                     n_bands=24, fmin=60.0, fmax=12000.0):
    """Log band-energy spectrogram of each snippet, flattened to one row per snippet.

    Values are in dB per time frame and frequency band, so both loudness
    (velocity) and spectral shape and decay (where the head was struck) count
    when comparing two rows.
    """
    nfft, nhop = int(round(frame * fs)), int(round(hop * fs))
    if snippets.shape[1] < nfft:
        raise ValueError(f"snippets ({snippets.shape[1] / fs:.3f}s) are shorter "
                         f"than one feature frame ({frame}s); widen PRE/POST")
    n_frames = 1 + (snippets.shape[1] - nfft) // nhop
    idx = np.arange(n_frames)[:, None] * nhop + np.arange(nfft)
    frames = snippets[:, idx] * np.hanning(nfft)  # (hits, frames, nfft)
    power = np.abs(np.fft.rfft(frames, axis=-1)) ** 2
    bands = power @ _band_matrix(fs, nfft, n_bands, fmin, fmax).T  # (hits, frames, bands)
    return 10 * np.log10(bands + 1e-12).reshape(len(snippets), n_frames * n_bands)


def drop_bounces(times, min_gap):
    """Keep a hit only if it is at least `min_gap` s after the last kept one.

    A stick bounce or ring right after a stroke is detected as a second hit,
    and it can be as loud as a real soft stroke, so a loudness threshold can't
    remove it. It always comes *right after* a stroke, though, so the earlier
    hit of any close pair is the real one.
    """
    kept = []
    for t in times:
        if not kept or t - kept[-1] >= min_gap:
            kept.append(t)
    return np.array(kept, dtype=float)


def analyze(x, fs=SAMPLE_RATE, pre=PRE, post=POST, times=None, min_gap=None, **detect_kwargs):
    """Hit times (s) in x, one feature row per hit, and each hit's peak level (dBFS).
    Pass `times` to use known hit times instead of detecting them, and
    `min_gap` to drop detected hits that follow another within that many s."""
    if times is None:
        times = refine_hits(x, detect_hits(x, fs, **detect_kwargs), fs)
        if min_gap:
            times = drop_bounces(times, min_gap)
    snippets = extract_snippets(x, times, fs, pre, post)
    levels = 20 * np.log10(np.abs(snippets).max(axis=1) + 1e-12)
    return times, snippet_features(snippets, fs), levels


# ---------------------------------------------------------------------------
# Known hit times for database recordings
# ---------------------------------------------------------------------------

def hits_on_grid(x, hits, gap, lead, fs=SAMPLE_RATE, tol=0.05):
    """Hit times for a recording of `hits` strokes `gap` s apart, the first
    about `lead` s in (how record_notes.py plays them).

    The detector can find extra hits (stick bounce, ringing, arm noise) or
    miss some. The strokes' spacing is known, though, so this only uses the
    detector to find where the grid starts (the recording and the arm don't
    start at exactly the same moment), then snaps each grid time to its
    stroke's attack. Returns (times, number detected, number on the grid).
    """
    expected = lead + gap * np.arange(hits)
    detected = detect_hits(x, fs)
    best = (0, float("inf"), 0.0)  # (-on grid, |offset|, offset): fewest misses, then smallest shift
    for d in detected:
        for e in expected:
            off = d - e
            if not -lead < off < 2 * gap:
                continue
            on = int(sum(np.min(np.abs(detected - (t + off))) <= tol for t in expected))
            best = min(best, (-on, abs(off), off))
    on_grid, off = -best[0], best[2]
    if on_grid:  # centre the grid on the hits it matched
        grid = expected + off
        resid = [detected[np.argmin(np.abs(detected - t))] - t for t in grid]
        resid = [r for r in resid if abs(r) <= tol]
        off += float(np.median(resid))
    times = refine_hits(x, expected + off, fs, search=0.03)
    return times, len(detected), on_grid


def hits_path(wav):
    """Where the known hit times of a database recording are kept."""
    return Path(wav).with_suffix(".hits.json")


def save_hits(wav, times, detected, on_grid):
    hits_path(wav).write_text(json.dumps(
        {"hits": [round(float(t), 5) for t in times], "detected": detected, "on_grid": on_grid}))


# ---------------------------------------------------------------------------
# Database and matching
# ---------------------------------------------------------------------------

@dataclass
class NoteDatabase:
    features: np.ndarray  # (n_hits, n_features)
    labels: np.ndarray    # (n_hits,) note name of each row
    sources: list         # (wav path, hit time) of each row, to track down bad examples
    scale: np.ndarray     # (n_features,) how much each feature varies between hits of one note
    levels: np.ndarray    # (n_hits,) peak level of each hit, dBFS
    labelled_files: int   # files whose hit times came from a .hits.json, not the detector


def within_note_scale(features, labels, min_db=1.0):
    """Per-feature spread (dB) between repeated hits of the same note.

    Distances are measured in these units, so features that are steady for a
    given note count more than ones that wobble from hit to hit anyway (noisy
    bands, the first frame). Floored at `min_db` so near-constant features
    (e.g. silent bands) don't get huge weights.
    """
    notes = set(labels)
    dof = len(labels) - len(notes)
    if dof < 1:  # every note has a single hit: nothing to estimate from
        return np.full(features.shape[1], min_db)
    resid = np.concatenate([features[labels == n] - features[labels == n].mean(axis=0) for n in notes])
    return np.maximum(np.sqrt((resid ** 2).sum(axis=0) / dof), min_db)


def load_database(db_dir, pre=PRE, post=POST, **detect_kwargs):
    """Every hit in db_dir/<note name>/*.wav, labelled with its folder's name.

    Hit times come from the recording's .hits.json (written by record_notes.py
    or `label-db`) when there is one, else from the detector.
    """
    feats, labels, sources, levels, labelled = [], [], [], [], 0
    for note_dir in sorted(p for p in Path(db_dir).iterdir() if p.is_dir()):
        for wav in sorted(note_dir.glob("*.wav")):
            known = None
            if hits_path(wav).exists():
                known = np.array(json.loads(hits_path(wav).read_text())["hits"])
                labelled += 1
            times, f, lv = analyze(load_wav(wav), pre=pre, post=post, times=known, **detect_kwargs)
            feats.append(f)
            levels.append(lv)
            labels += [note_dir.name] * len(times)
            sources += [(str(wav), float(t)) for t in times]
    if not labels:
        raise ValueError(f"no hits found in {db_dir}/<note name>/*.wav")
    features, labels = np.concatenate(feats), np.array(labels)
    return NoteDatabase(features, labels, sources, within_note_scale(features, labels),
                        np.concatenate(levels), labelled)


@dataclass
class Match:
    note: str                  # closest note
    distance: float            # distance to the closest example of `note` (see _distance)
    runner_up: str | None      # second-closest note (None if the database has one note)
    runner_up_distance: float  # same, for runner_up


def _distance(a, b, scale):
    """RMS feature difference, in units of how much hits of one note vary.

    Two repeat hits of the same note come out around 1.4 (sqrt 2) apart.
    """
    return np.sqrt(cdist(a / scale, b / scale, "sqeuclidean") / a.shape[1])


def match(features, db):
    """Closest database note for each feature row (nearest neighbour)."""
    notes = sorted({str(n) for n in db.labels})
    d = _distance(features, db.features, db.scale)
    per_note = np.stack([d[:, db.labels == n].min(axis=1) for n in notes], axis=1)
    matches = []
    for row in per_note:
        best, *rest = np.argsort(row)
        second = rest[0] if rest else None
        matches.append(Match(
            notes[best], float(row[best]),
            notes[second] if second is not None else None,
            float(row[second]) if second is not None else float("nan"),
        ))
    return matches


def leave_one_out(db):
    """Predicted note for every database hit, matched against the others.

    Hits from the same take sound more alike than hits from different takes,
    so when a note has several takes, a hit is only compared with the other
    takes. That gives a fairer estimate of how a new recording will do.
    """
    d = _distance(db.features, db.features, db.scale)
    files = np.array([path for path, _ in db.sources])
    takes = {n: len(set(files[db.labels == n])) for n in set(db.labels)}
    has_other_takes = np.array([takes[n] > 1 for n in db.labels])
    d[(files[:, None] == files[None, :]) & has_other_takes[:, None]] = np.inf
    np.fill_diagonal(d, np.inf)
    return db.labels[d.argmin(axis=1)]


# ---------------------------------------------------------------------------
# Score
# ---------------------------------------------------------------------------

def build_score(times, notes, lead_in=1.0):
    """[(note, seconds since previous hit)], the format MY_SCORE uses.

    The first gap is `lead_in`, not the silence before the first hit in the
    recording: it is the time the arm gets to travel to its first note.
    """
    gaps = np.diff(times, prepend=times[0] - lead_in) if len(times) else []
    return [(n, round(float(g), 4)) for n, g in zip(notes, gaps)]


def transcribe(x, db, lead_in=1.0, pre=PRE, post=POST, min_gap=0.2, **detect_kwargs):
    """Score for recording x. Returns (score, hit times, matches)."""
    times, feats, _ = analyze(x, pre=pre, post=post, min_gap=min_gap, **detect_kwargs)
    matches = match(feats, db)
    return build_score(times, [m.note for m in matches], lead_in), times, matches


def check_playable(score):
    """What send_trajectory.py says about the score: a list of warnings
    (empty if none), or None if it can't be imported here (no ROS)."""
    try:
        from send_trajectory import build_trajectory, speed_warnings
    except ImportError:
        return None
    try:
        points, warnings = build_trajectory(score)
    except (KeyError, ValueError) as e:
        return [f"NOT PLAYABLE: {e}"]
    return warnings + speed_warnings(points)


def save_score(score, path):
    """Write the score as JSON, one [note, gap] per line (read by send_trajectory.py)."""
    lines = ",\n".join(f"  {json.dumps([n, g])}" for n, g in score)
    Path(path).write_text(f"[\n{lines}\n]\n")


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def cmd_transcribe(args):
    db = load_database(args.db, pre=args.pre, post=args.post)
    x = load_wav(args.wav)
    score, times, matches = transcribe(x, db, args.lead_in, args.pre, args.post,
                                       min_gap=args.min_gap, height=args.height)

    print(f"{len(times)} hits in {args.wav} (hits closer than {args.min_gap} s after another "
          f"are treated as bounces; threshold {args.height:.0%} of the loudest; "
          f"lower --height if soft hits are missing)")
    print("dist: how far each hit is from its note's closest database example, in units of how much\n"
          "repeat hits of one note vary (~1.4 = as close as two hits of the same note). A runner-up\n"
          "nearly as close means the note is a toss-up between the two.")
    print(f"{'#':>3} {'time':>8} {'gap':>7}  {'note':<8} {'dist':>5}   runner-up (dist)")
    for i, ((note, gap), t, m) in enumerate(zip(score, times, matches), 1):
        runner_up = f"{m.runner_up} ({m.runner_up_distance:.2f})" if m.runner_up else ""
        print(f"{i:>3} {t:8.3f} {gap:7.3f}  {note:<8} {m.distance:5.2f}   {runner_up}")

    if args.out:
        save_score(score, args.out)
        print(f"Score written to {args.out}")

    problems = check_playable(score)
    if problems is None:
        print("(send_trajectory.py can't be imported here, so playability wasn't checked)")
    elif problems:
        print("send_trajectory.py says:")
        for p in problems:
            print(f"  {p}")
    else:
        print("send_trajectory.py can play this score without warnings.")


def cmd_check_db(args):
    db = load_database(args.db, pre=args.pre, post=args.post)
    files = {path for path, _ in db.sources}
    counts = Counter(db.labels)
    print(f"{args.db}: {len(counts)} notes, {len(db.labels)} hits from {len(files)} files")
    if db.labelled_files < len(files):
        print(f"  {len(files) - db.labelled_files} files have no .hits.json, so their hits come "
              "from the detector and may include extra ones; run label-db to fix")
    print("  level: median peak of the note's hits, dBFS (+/- spread). If the speeds of one\n"
          "  position (v0/v1/v2) have about the same level, the robot isn't playing them\n"
          "  differently enough for matching to tell them apart.")
    for note in sorted(counts):
        lv = db.levels[db.labels == note]
        spread = (np.percentile(lv, 75) - np.percentile(lv, 25)) / 2
        print(f"  {note:<8} {counts[note]:>4} hits   level {np.median(lv):6.1f} dB (+/- {spread:.1f})")
    if len(counts) < 2:
        return

    predicted = leave_one_out(db)
    correct = int((predicted == db.labels).sum())
    print(f"\nEach hit matched against the rest of the database: "
          f"{correct}/{len(predicted)} correct ({correct / len(predicted):.0%})")
    confusions = Counter((a, b) for a, b in zip(db.labels, predicted) if a != b)
    if confusions:
        print("Most often mistaken (actual -> matched as):")
        for (actual, got), n in confusions.most_common(10):
            print(f"  {actual:<8} -> {got:<8} {n:>3}x")


def label_file(wav, hits, gap, lead):
    """Find and save the known hit times of one database recording.
    Returns a one-line report, and whether the file needs a listen."""
    times, detected, on_grid = hits_on_grid(load_wav(wav), hits, gap, lead)
    save_hits(wav, times, detected, on_grid)
    suspect = on_grid < hits - 2  # the grid fit is shaky
    note = ""
    if detected > hits:
        note += f"  ({detected - hits} extra ignored)"
    if suspect:
        note += "  CHECK: few hits line up with the stroke spacing; re-record this one"
    return f"{wav}: detector found {detected}, {on_grid}/{hits} on the grid{note}", suspect


def cmd_label_db(args):
    wavs = sorted(Path(args.db).glob("*/*.wav"))
    if not wavs:
        raise SystemExit(f"no recordings in {args.db}/<note name>/*.wav")
    suspect = []
    for wav in wavs:
        if hits_path(wav).exists() and not args.force:
            continue
        line, bad = label_file(wav, args.hits, args.gap, args.lead)
        print(line)
        if bad:
            suspect.append(wav)
    print(f"\nLabelled {args.db}. {len(suspect)} file(s) to check."
          f" Next: check-db {args.db}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Turn a drum recording into a robot score.")
    sub = parser.add_subparsers(dest="command", required=True)

    window = argparse.ArgumentParser(add_help=False)
    window.add_argument("--pre", type=float, default=PRE,
                        help=f"snippet length before each hit, s (default {PRE})")
    window.add_argument("--post", type=float, default=POST,
                        help=f"snippet length after each hit, s (default {POST})")

    t = sub.add_parser("transcribe", parents=[window], help="recording -> score")
    t.add_argument("wav", help="recording to transcribe")
    t.add_argument("--db", required=True, help="note database folder (see module docstring)")
    t.add_argument("-o", "--out", help="save the score as JSON, for send_trajectory.py")
    t.add_argument("--lead-in", type=float, default=1.0,
                   help="gap before the first note, s: time for the arm to get there (default 1.0)")
    # Low on purpose: a performance mixes soft (v0) and loud (v2) strokes, and
    # at 0.5 the soft ones fall under half the loudest and are dropped. Raise
    # it if ringing or room noise shows up as extra hits.
    t.add_argument("--height", type=float, default=0.1,
                   help="hit threshold in the recording, as a fraction of its loudest hit (default 0.1)")
    t.add_argument("--min-gap", type=float, default=0.2,
                   help="a hit this soon (s) after another is a stick bounce and is dropped; "
                   "lower it if fast real notes go missing (default 0.2)")
    t.set_defaults(func=cmd_transcribe)

    c = sub.add_parser("check-db", parents=[window], help="how well the database's notes can be told apart")
    c.add_argument("db", help="note database folder")
    c.set_defaults(func=cmd_check_db)

    lab = sub.add_parser(
        "label-db",
        help="save the real hit times of record_notes.py recordings (.hits.json), "
        "so check-db and transcribe ignore extra detected hits")
    lab.add_argument("db", help="note database folder")
    lab.add_argument("--hits", type=int, default=8, help="strokes per recording (record_notes.py --hits, default 8)")
    lab.add_argument("--gap", type=float, default=0.5, help="seconds between strokes (record_notes.py --gap, default 0.5)")
    lab.add_argument("--lead", type=float, default=0.5, help="seconds before the first stroke (record_notes.py --lead, default 0.5)")
    lab.add_argument("--force", action="store_true", help="redo files that already have a .hits.json")
    lab.set_defaults(func=cmd_label_db)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
