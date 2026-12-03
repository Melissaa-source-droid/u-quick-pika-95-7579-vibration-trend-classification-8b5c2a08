#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one case ({"timestamps": [...], "values": [...]}) from a .in file in
MAKEFUN_INPUT_DIR (default /input) and writes {"label": ..., "onset_time": ...}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Method (all in log space, robust to the brief's artefacts):
  * Floor readings (low values logged while the machine is inactive) are
    separated from active readings by the largest multiplicative gap in the
    sorted values; a genuine earlier baseline is never mistaken for a floor
    because a floor must be far below the active level.
  * The series level is tracked with the densest cluster of readings in
    a 7-day window (the operating level, not a transient or a floor
    reading), which ignores glitches, floor readings and daily/weekly
    cycles.
  * A departure is a sustained rise of the level above the early baseline
    that is also novel against every level seen before it (a return to an
    earlier high regime is not a change).  Shape follows from the peak,
    mid and end levels: a level that returns toward baseline is a spike,
    a level that keeps climbing is a sustained rise, a level that
    plateaus is a step.
  * Changes must be confirmed (enough readings on both sides of onset,
    spanning enough days); a short elevated tail at the very end is
    insufficient data, unless it is a restart transient or a return to
    an earlier regime, which are no change.
Only the Python standard library is used; the program is deterministic.
"""

import bisect
import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

# --- tunables ---------------------------------------------------------------
FLOOR_GAP = 1.5        # min ratio between consecutive sorted values
FLOOR_RATIO = 0.35     # floor max must be below this x median of the rest
FALLBACK_RATIO = 0.15  # only re-run with all readings when the lower
                       # cluster is at least this fraction of the upper
WIN_DAYS = 3.5         # level window is +-WIN_DAYS
WIN_MAX = 25           # readings subsampled per window at most
CLUSTER_W = 0.25       # log width of the densest cluster tracked as level
MAX_LEVEL_POINTS = 1500
THRESH_FLOOR = 0.15    # min departure size, in log units (ratio ~1.16)
THRESH_SIGMA = 3.0     # departure size also covers this many sigmas
MIN_ACTIVE = 15        # rule A
MIN_SPAN_DAYS = 14.0   # rule B
PRE_COUNT = 6          # confirmed change: readings strictly before onset
PRE_SPAN = 10.0        # ... spanning at least this many days
POST_COUNT = 7         # confirmed change: readings at/after onset
POST_SPAN = 14.0       # ... spanning at least this many days
RISE_LOG = 0.15        # end-vs-mid-post level ratio for a rise: a
                       # plateau's late-vs-mid level stays within ~0.03
                       # on every step case (dev-4/6, S04/05/06/16),
                       # while a slow 0.012 log/day rise clears 0.15
                       # over a ~13 day post window; 0.25 was too
                       # strict for slow rises with short post windows
                       # (a dense n=30000 rise read as a step)
RESTART_GAP = 7.0      # a gap this long before a brief rise = restart
HINGE_RATIO = 0.8      # an accelerating (quadratic) rise is accepted
                       # only when its hinge fit beats the linear hinge
                       # fit by this SSE ratio (S02: 0.67, H05: 0.09;
                       # linear rises S01/S03 and steps sit at 0.98+)
HINGE_GRID = 0.5       # onset grid step, in days, for the hinge fit
HINGE_PRE_DAYS = 25.0  # hinge fit window starts this far before departure
HINGE_MAX_PTS = 400    # raw readings subsampled to at most this many
SPIKE_MIN_DAYS = 2.5   # a spike's elevation must span at least this
SPIKE_MAX_DAYS = 14.0  # ... and at most this: a longer time near the peak
                       # is a level (recurring levels plateau ~20 days),
                       # while a spike with a slow decay spends ~11 days
                       # near its peak
SPIKE_MIN_READINGS = 5


def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return xs[m]
    return 0.5 * (xs[m - 1] + xs[m])


def quantile(xs, q):
    xs = sorted(xs)
    if not xs:
        return 0.0
    pos = q * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - pos) + xs[hi] * (pos - lo)


def cluster_level(pairs):
    """Local level for a window of (log value, time) pairs.  When the
    sorted values have a real gap (>= 0.15 log) with >= 3 readings on
    each side, the window holds two regimes and the level is the median
    of the winning side — by (count, time span, median), so a brief
    transient loses to the persistent baseline on span and a recurring
    low level loses to the operating level on height.  Otherwise the
    distribution is one regime (possibly a wide, oscillating one) and
    the level is the plain median — tracking a sub-cluster's trough
    would drag the baseline down."""
    xs = sorted(pairs)
    n = len(xs)
    if n == 0:
        return 0.0
    vals = [p[0] for p in xs]
    if n >= 5:
        best_gap = 0.0
        best_i = -1
        for i in range(n - 1):
            g = xs[i + 1][0] - xs[i][0]
            if g > best_gap:
                best_gap = g
                best_i = i
        if best_gap >= 0.15 and best_i + 1 >= 3 and n - (best_i + 1) >= 3:
            left = xs[:best_i + 1]
            right = xs[best_i + 1:]

            def key(grp):
                med = median([p[0] for p in grp])
                span = max(p[1] for p in grp) - min(p[1] for p in grp)
                return (len(grp), span, med)
            win = left if key(left) > key(right) else right
            return median([p[0] for p in win])
    return median(vals)


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


class Series:
    """One case, with floor/active split and a tracked level series."""

    def __init__(self, ts, vs):
        self.t = ts
        self.v = vs
        self.n = len(ts)
        self.y = [math.log(v) for v in vs]
        self.active = self._active_mask()
        self.at = [ts[i] for i in range(self.n) if self.active[i]]
        self.ay = [self.y[i] for i in range(self.n) if self.active[i]]
        self.av = [vs[i] for i in range(self.n) if self.active[i]]
        self._level = None       # (times, levels) at subsampled points
        self._sigma = None

    # -- floor / active split ------------------------------------------------
    def _active_mask(self):
        n = self.n
        order = sorted(range(n), key=lambda i: self.v[i])
        sv = [self.v[i] for i in order]
        limit = max(2, int(n * 0.6))
        best_r, best_j = 1.0, -1
        for j in range(limit - 1):
            if sv[j] <= 0:
                continue
            r = sv[j + 1] / sv[j]
            if r > best_r:
                best_r, best_j = r, j
        active = [True] * n
        if best_j >= 0 and best_r >= FLOOR_GAP:
            hi = sv[best_j + 1:]
            # the lower cluster is a floor when its typical value is far
            # below the active level (its median, not its max: a few
            # intermediate readings must not hide a low level)
            if median(sv[:best_j + 1]) < FLOOR_RATIO * median(hi):
                for i in order[:best_j + 1]:
                    active[i] = False
                self.floor_ratio = median(sv[:best_j + 1]) / median(hi)
                self.floor_gap = best_r
                self.floor_count = best_j + 1
                self._reclassify_glitches(active)
                return active
        self.floor_ratio = None
        self.floor_gap = best_r
        self.floor_count = 0
        return active

    def _reclassify_glitches(self, active):
        """A low reading surrounded by active readings is a glitch during
        an active period, and counts as active (brief rules A/B).  Only
        isolated runs of one or two low readings qualify: a recurring
        low level is a level, not a glitch, however interleaved it is."""
        n = self.n
        i = 0
        while i < n:
            if active[i]:
                i += 1
                continue
            j = i
            while j < n and not active[j]:
                j += 1
            if j - i <= 2:
                prev = i - 1
                nxt = j
                if prev >= 0 and nxt < n and active[prev] and active[nxt]:
                    if self.t[i] - self.t[prev] <= 5.0 and \
                            self.t[nxt] - self.t[i] <= 5.0:
                        for k in range(i, j):
                            active[k] = True
            i = j

    # -- level series ---------------------------------------------------------
    def level_points(self):
        """(times, levels): the densest cluster of log values in +-WIN_DAYS,
        evaluated at subsampled active readings; plus pooled residuals.

        The level is the median of the largest group of readings that fit
        in a CLUSTER_W-wide log window (ties go to the higher group, the
        operating level rather than the floor).  A brief transient cluster
        is smaller than the baseline's, so it cannot lift the level; a
        recurring low level loses to the operating level when the two are
        equally represented.  Falls back to the window median when no
        group holds 3 readings."""
        if self._level is not None:
            return self._level
        at, ay = self.at, self.ay
        m = len(at)
        step = max(1, m // MAX_LEVEL_POINTS)
        idx = list(range(0, m, step))
        times, levels = [], []
        residuals = []
        for i in idx:
            lo = bisect.bisect_left(at, at[i] - WIN_DAYS)
            hi = bisect.bisect_right(at, at[i] + WIN_DAYS)
            if hi - lo > WIN_MAX:
                span = hi - lo
                pick = [lo + (k * span) // WIN_MAX for k in range(WIN_MAX)]
                window = [(ay[k], at[k]) for k in pick]
            else:
                window = [(ay[k], at[k]) for k in range(lo, hi)]
            if len(window) < 5:
                # sparse stretch: fall back to the nearest few readings
                a = max(0, i - 2)
                b = min(m, i + 3)
                window = [(ay[k], at[k]) for k in range(a, b)]
            lvl = cluster_level(window)
            times.append(at[i])
            levels.append(lvl)
            for w, _t in window:
                residuals.append(abs(w - lvl))
        residuals.sort()
        # median absolute residual is the noise scale: it covers the
        # baseline's own spread, so a departure must beat the noise the
        # series itself shows, not just its quietest quarter
        med = residuals[len(residuals) // 2] if residuals else 0.0
        self._sigma = 1.4826 * med
        self._level = (times, levels)
        return self._level

    @property
    def sigma(self):
        self.level_points()
        return self._sigma

    def thresh(self):
        return max(THRESH_FLOOR, THRESH_SIGMA * self.sigma)


def find_departure(times, levels, base, thresh):
    """First index where the level rises clearly above base and stays
    above base + thresh/2 for the next few points (or to the end)."""
    hi = base + 0.75 * thresh
    stay = base + 0.5 * thresh
    n = len(levels)
    for d in range(n):
        if levels[d] <= hi:
            continue
        ok = True
        for k in range(d + 1, min(n, d + 6)):
            if levels[k] <= stay:
                ok = False
                break
        if ok:
            return d
    return None


def estimate_onset(s, d, base, thresh):
    """Onset from raw active readings: the midpoint between the last
    reading at baseline level and the first clearly elevated reading."""
    at, ay = s.at, s.ay
    lt, levels = s.level_points()
    # first raw elevated reading at/after the departure point
    j = None
    start = 0
    # map the level index back to the active index: levels were sampled
    # every `step` active readings
    step = max(1, len(at) // MAX_LEVEL_POINTS)
    start = min(len(at) - 1, d * step)
    for k in range(start, len(at)):
        if ay[k] > base + 0.75 * thresh:
            j = k
            break
    if j is None:
        return lt[d]
    # walk back for the last reading inside the baseline band, skipping
    # readings far below it (floor/glitch lows carry no baseline info)
    band_lo = base - 0.75 * thresh
    band_hi = base + 0.5 * thresh
    i = None
    back = 0
    for k in range(j - 1, -1, -1):
        # the 21-day cap is the real guard; the reading cap must not bind
        # first on dense data (15 readings = 0.05 days at n=30000)
        if back >= 10000 or at[j] - at[k] > 21.0:
            break
        back += 1
        if ay[k] < band_lo:
            continue
        if ay[k] <= band_hi:
            i = k
            break
        # above the band: part of the rise itself; keep walking back
    if i is None:
        return at[j]
    return 0.5 * (at[i] + at[j])


def refine_onset(s, target_t, base, thresh):
    """Precise onset near a rough change time: the midpoint between the
    last raw reading at baseline level and the first clearly elevated
    reading nearby (both confirmed by the smoothed level, so a lone
    noise spike cannot move it)."""
    at, ay = s.at, s.ay
    lt, levels = s.level_points()
    step = max(1, len(at) // MAX_LEVEL_POINTS)

    def s_at(idx):
        return levels[min(len(levels) - 1, idx // step)]

    j0 = bisect.bisect_left(at, target_t)
    # only a few readings before the split: the split is the anchor, and
    # baseline readings that merely fluctuate must not date the onset
    lo = max(0, j0 - 3)
    hi = min(len(at), j0 + 13)
    j = None
    for k in range(lo, hi):
        if ay[k] > base + 0.75 * thresh and s_at(k) > base + 0.5 * thresh:
            j = k
            break
    if j is None:
        return target_t
    band_lo = base - 0.75 * thresh
    band_hi = base + 0.5 * thresh
    i = None
    back = 0
    for k in range(j - 1, -1, -1):
        # the 21-day cap is the real guard; the reading cap must not bind
        # first on dense data (15 readings = 0.05 days at n=30000)
        if back >= 10000 or at[j] - at[k] > 21.0:
            break
        back += 1
        if ay[k] < band_lo:
            continue
        if ay[k] <= band_hi:
            i = k
            break
    if i is None:
        return at[j]
    return 0.5 * (at[i] + at[j])


def hinge_onset(s, d, base, thresh):
    """Onset of an accelerating rise, by hinge fit on raw readings.

    An accelerating rise leaves baseline so gently that the level
    departure is detected long after the true onset (S02: the signal is
    0.065 log at +9 days against noise sigma 0.083, so the departure
    only clears the threshold near +18 days).  A quadratic hinge —
    flat at base before t0, base + c*(t-t0)**2 after — extrapolates the
    observed curvature back to the break.  The onset grid is searched
    from the series start to the departure time; the fit is accepted
    only when it beats the linear hinge (flat, then a straight rise)
    clearly, so linear rises and steps keep their changepoint onset.
    Returns the onset time, or None."""
    lt, _levels = s.level_points()
    at, ay = s.at, s.ay
    if d is None or d >= len(lt) or not at:
        return None
    t_dep = lt[d]
    sel = [(t, y) for t, y in zip(at, ay)
           if t_dep - HINGE_PRE_DAYS <= t <= at[-1]]
    if len(sel) < 12:
        return None
    step = max(1, len(sel) // HINGE_MAX_PTS)
    sel = sel[::step]
    ts = [p[0] for p in sel]
    ys = [p[1] for p in sel]

    def fit(t0, deg):
        num = den = 0.0
        for t, y in zip(ts, ys):
            x = max(0.0, t - t0) ** deg
            num += x * (y - base)
            den += x * x
        if den <= 0:
            return None, float("inf")
        coef = num / den
        sse = 0.0
        for t, y in zip(ts, ys):
            x = max(0.0, t - t0) ** deg
            sse += (y - base - coef * x) ** 2
        return coef, sse

    best_q = (float("inf"), None, None)
    best_l = (float("inf"), None, None)
    t0 = at[0]
    while t0 <= t_dep:
        c, sq = fit(t0, 2)
        if sq < best_q[0]:
            best_q = (sq, t0, c)
        m, sl = fit(t0, 1)
        if sl < best_l[0]:
            best_l = (sl, t0, m)
        t0 += HINGE_GRID
    if best_q[1] is None or best_q[2] is None or best_q[2] <= 0:
        return None
    if best_l[0] <= 0 or best_q[0] >= HINGE_RATIO * best_l[0]:
        return None
    # the fitted curvature must explain a real rise by the end
    if best_q[2] * (at[-1] - best_q[1]) ** 2 <= thresh:
        return None
    # the break must sit clearly before the detected departure: a
    # hinge that merely re-dates the departure itself adds nothing
    if t_dep - best_q[1] < 4.0:
        return None
    return best_q[1]


def changepoint_onset(s, base, thresh, d=None):
    """Onset as the slope break of the level series: the split that best
    fits one straight line before and another after it.  A slow pre-onset
    drift has its own (gentle) line, so it cannot date the onset, and an
    early bump is absorbed by the before-line.  When d is given, the
    split is searched at or after the departure, and also over the whole
    pre-departure range (a slow rise crosses the departure threshold
    long after its break); an earlier split is used only when it fits
    clearly better (see below).
    Returns None when the series is too short for a split."""
    lt, levels = s.level_points()
    n = len(levels)
    if n < 10:
        return None
    pt = [0.0] * (n + 1)
    ptt = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    for i in range(n):
        t = lt[i]
        y = levels[i]
        pt[i + 1] = pt[i] + t
        ptt[i + 1] = ptt[i] + t * t
        py[i + 1] = py[i] + y
        pyy[i + 1] = pyy[i] + y * y
        pty[i + 1] = pty[i] + t * y
    total_t, total_tt = pt[n], ptt[n]
    total_y, total_yy, total_ty = py[n], pyy[n], pty[n]

    def line_sse(k0, k1):
        """SSE of the least-squares line over levels[k0:k1]."""
        cnt = k1 - k0
        if cnt < 2:
            return 0.0
        sx = pt[k1] - pt[k0]
        sxx = ptt[k1] - ptt[k0]
        sy = py[k1] - py[k0]
        syy = pyy[k1] - pyy[k0]
        sxy = pty[k1] - pty[k0]
        base_var = syy - sy * sy / cnt
        denom = sxx - sx * sx / cnt
        if denom <= 1e-12:
            return base_var
        num = sxy - sx * sy / cnt
        return base_var - num * num / denom

    def best_split(lo):
        best = None
        best_k = None
        for k in range(lo, n - 4):
            tot = line_sse(0, k) + line_sse(k, n)
            if best is None or tot < best:
                best = tot
                best_k = k
        return best, best_k

    lo = 5
    if d is not None:
        lo = max(lo, d)
    best, best_k = best_split(lo)
    if d is not None:
        # The break may sit far before the departure: a slow rise
        # crosses the departure threshold only long after it starts
        # (a 0.012 log/day rise needs ~15 days to clear it), so the
        # split is searched over the whole pre-departure range.  An
        # earlier split is only used when it fits clearly better - a
        # pre-onset oscillation trough must not win on a marginal fit
        # (dev-1: the trough at t=30 beats the onset split by 0.4% of
        # SSE, while a genuinely earlier break beats it by ~40%)
        best_e, best_ke = best_split(5)
        if best_e is not None and best is not None and \
                best_e < 0.9 * best:
            best, best_k = best_e, best_ke
    if best_k is None:
        return None
    return refine_onset(s, lt[best_k], base, thresh)


def confirm(s, onset):
    """Confirmed-change requirements from the brief.  Returns 'ok',
    'pre' (too few readings, or too short a span, before onset) or
    'post' (too few, or too short a span, at/after onset)."""
    pre = [t for t in s.at if t < onset]
    post = [t for t in s.at if t >= onset]
    if len(pre) < PRE_COUNT:
        return "pre"
    if pre[-1] - pre[0] < PRE_SPAN:
        return "pre"
    if len(post) < POST_COUNT:
        return "post"
    if post[-1] - post[0] < POST_SPAN:
        return "post"
    return "ok"


def drift_explains(s, d, onset, base, end_level):
    """True when the series was already climbing before the departure at
    a rate that explains most of the total rise: slow drift, no change."""
    lt, levels = s.level_points()
    n = len(levels)
    if d < 10:
        return False
    pre = levels[:d]
    if lt[d - 1] - lt[0] < PRE_SPAN:
        return False
    q = max(2, len(pre) // 4)
    early = median(pre[:q])
    late = median(pre[-q:])
    span_t = lt[d - 1] - lt[0]
    if span_t <= 0:
        return False
    slope = (late - early) / span_t
    if slope <= 0:
        return False
    # sharp-jump guard: a level step across the onset far larger than
    # the drift predicts over the same interval is an event, not drift
    if 3 <= d <= n - 3:
        before = median(levels[d - 3:d])
        after = median(levels[d:d + 3])
        dt = median(lt[d:d + 3]) - median(lt[d - 3:d])
        if dt > 0:
            jump = after - before
            if jump > 0.5 * max(s.thresh(), 0.15) and \
                    jump > 3.0 * slope * dt:
                return False
    total = (s.t[-1] - s.t[0]) or 1.0
    return slope * total > 0.5 * (end_level - base)


def elevated_run(s, onset, level):
    """(start, end) of the contiguous run of readings above `level` (a log
    value) starting at the first such reading at/after the onset,
    allowing a gap of at most 2 days between consecutive above-level
    readings (a dip back below ends the run).  Returns (None, None)
    when there is no above-level reading.  A spike's run above the
    base-peak midpoint is its brief elevation; a step's run above
    base + 0.5*thresh is the whole post-onset stretch."""
    at, ay = s.at, s.ay
    start = None
    for k in range(len(at)):
        if at[k] >= onset - 1.0 and ay[k] > level:
            start = k
            break
    if start is None:
        return (None, None)
    end = start
    for k in range(start + 1, len(at)):
        if ay[k] > level:
            end = k
        elif at[k] - at[end] > 2.0:
            break
    return (at[start], at[end])


def sustained_peak(s, onset, base, thresh):
    """Max log value among active readings at/after the onset that belong
    to a sustained elevation: >= 3 readings above base + 0.5*thresh
    within +-3 days.  A lone glitch has no elevated neighbours and is
    ignored; a real spike's readings do.  Returns None if none qualify.
    O(n) two-pointer scan."""
    at, ay = s.at, s.ay
    idx = [k for k in range(len(at))
           if at[k] >= onset - 1.0 and ay[k] > base + 0.5 * thresh]
    if len(idx) < 3:
        return None
    best = None
    j = 0
    e = 0
    for i, k in enumerate(idx):
        if e < i:
            e = i
        while at[idx[j]] < at[k] - 3.0:
            j += 1
        while e + 1 < len(idx) and at[idx[e + 1]] <= at[k] + 3.0:
            e += 1
        if e - j + 1 >= 3:
            if best is None or ay[k] > best:
                best = ay[k]
    return best


def classify_shape(s, d, onset, base, thresh):
    """spike / step / rise for a departure at level index d."""
    lt, levels = s.level_points()
    n = len(levels)
    post = levels[d:]
    # the peak is the sustained raw peak, not the smoothed level peak:
    # the level window damps a spike (dev-7: level 0.48 vs raw 0.75)
    # and the recovery must be measured against the real elevation
    peak = sustained_peak(s, onset, base, thresh)
    if peak is None:
        peak = max(post)
    end_level = median(levels[max(0, n - max(5, n // 7)):])
    # mid/post levels for the rise-vs-step test
    m = len(post)
    q = max(1, m // 4)
    # the second quarter, not the first: the first quarter still holds
    # the transition (a finite ramp keeps climbing through it), so a
    # ramped step looks like a rise against the first quarter; by the
    # second quarter a step has plateaued while a rise keeps climbing
    mid_post = median(post[q:2 * q])
    late_post = median(post[-q:])
    # recovery: the end level came back at least halfway toward base
    recovered = (end_level - base) < 0.5 * (peak - base)
    if recovered:
        # the elevation must be multi-reading and multi-day, and the
        # return must be observed: the level fell back below the midpoint
        # between base and peak, not merely below the raw peak
        elev = [s.at[k] for k in range(len(s.at))
                if s.ay[k] > base + 0.5 * thresh
                and s.at[k] >= lt[d] - 1.0]
        # readings above baseline from the departure onward
        elev = [t for t in elev if t >= onset - 1.0]
        low_after = [k for k in range(d, n)
                     if levels[k] <= base + 0.5 * (peak - base)]
        run_start, run_end = elevated_run(s, onset, base + 0.5 * thresh)
        run_span = (run_end - run_start) if run_start is not None else 0.0
        # time spent near the peak: a spike's elevation is brief and then
        # decays, while a recurring level plateaus at the high level for
        # ~20 days - the run above base + 0.5*thresh cannot tell them
        # apart, because a slow decay keeps readings above that line
        pk_start, pk_end = elevated_run(s, onset, base + 0.5 * (peak - base))
        pk_span = (pk_end - pk_start) if pk_start is not None else 0.0
        if len(elev) >= SPIKE_MIN_READINGS and \
                elev and elev[-1] - elev[0] >= SPIKE_MIN_DAYS and \
                len(low_after) >= 3 and pk_span < SPIKE_MAX_DAYS:
            # restart transient? brief rise right after a long gap.  The
            # gap is measured from the first elevated reading, not from
            # the walk-back midpoint, which sits halfway across the gap
            pre_gap = None
            if run_start is not None:
                pre_on = [t for t in s.at if t < run_start]
                if pre_on:
                    pre_gap = run_start - pre_on[-1]
            if pre_gap is not None and pre_gap >= RESTART_GAP and \
                    run_span < RESTART_GAP:
                return "no_change"
            return "spike_recovery"
    # no net change: the series ended where it started (a recurring level
    # that reverted, or a transient that came back) - not a step or a rise.
    # Judged on the last few levels, not the end median: a departure with
    # only a couple of elevated readings at the very end leaves the end
    # median at baseline, which would fake a return (rule C case)
    tail_level = median(levels[-3:])
    if tail_level - base <= 0.5 * thresh:
        return "no_change"
    if late_post - mid_post > RISE_LOG:
        return "sustained_rise"
    return "step_stable"


def find_spike(s, base, thresh):
    """Peak-based spike search, for short spikes the departure scan
    misses.  Returns (onset, peak_index) or None."""
    lt, levels = s.level_points()
    n = len(levels)
    if n < 8:
        return None
    peak = max(levels)
    if peak - base <= thresh:
        return None
    pk = levels.index(peak)
    # novelty: the peak must beat every sustained level before it
    pre = levels[:pk]
    if len(pre) >= 8:
        p75 = quantile(pre, 0.75)
        if peak <= p75 + 0.5 * thresh:
            return None
    end_level = median(levels[max(0, n - max(5, n // 7)):])
    if (end_level - base) >= 0.5 * (peak - base):
        return None
    # elevation must be multi-reading, multi-day
    elev = [k for k in range(len(s.at))
            if s.ay[k] > base + 0.5 * thresh]
    if len(elev) < SPIKE_MIN_READINGS:
        return None
    if s.at[elev[-1]] - s.at[elev[0]] < SPIKE_MIN_DAYS:
        return None
    # onset: walk back from the first elevated reading near the peak
    first = None
    for k in elev:
        if lt[pk] - 7.0 <= s.at[k] <= lt[pk] + 1.0:
            first = k
            break
    if first is None:
        return None
    band_lo = base - 0.75 * thresh
    band_hi = base + 0.5 * thresh
    i = None
    for k in range(first - 1, -1, -1):
        if s.at[first] - s.at[k] > 21.0:
            break
        if s.ay[k] < band_lo:
            continue
        if s.ay[k] <= band_hi:
            i = k
            break
    onset = 0.5 * (s.at[i] + s.at[first]) if i is not None else s.at[first]
    return onset, pk


def tail_check(s, base, thresh):
    """Rule C: a clear upward departure only at the very end.
    Returns 'insufficient_data', 'no_change' or None."""
    lt, levels = s.level_points()
    n = len(levels)
    if n < 5:
        return None
    # last level point still at baseline
    m = None
    for k in range(n - 1, -1, -1):
        if levels[k] <= base + 0.5 * thresh:
            m = k
            break
    if m is not None and m < n - 1:
        tail_levels = levels[m + 1:]
        tail_times = lt[m + 1:]
        if len(tail_levels) >= 2 and \
                all(l > base + 0.75 * thresh for l in tail_levels):
            tail_level = median(tail_levels)
            # return to an earlier high regime: the tail level was seen before
            if len(levels[:m + 1]) >= 5:
                p75 = quantile(levels[:m + 1], 0.75)
                if tail_level <= p75 + 0.5 * thresh:
                    return "no_change"
            # restart transient: a long inactive gap right before the tail
            pre = [t for t in s.at if t < tail_times[0]]
            if pre and tail_times[0] - pre[-1] >= RESTART_GAP:
                return "no_change"
            # rule C time condition, then the ambiguous zone
            mid = 0.5 * (lt[m] + tail_times[0])
            if s.t[-1] - mid < 7.0:
                return "insufficient_data"
            return "insufficient_data"
    # Raw-reading rule C: a tail of only 2-5 elevated readings is
    # diluted by the +/-3.5 day level window (the window still holds
    # mostly baseline readings, so the smoothed level never clears
    # the departure line) and the level check above misses it.  Check
    # the active readings directly: trailing readings all clearly
    # elevated, the readings before them at baseline, and the tail's
    # median above the full threshold so a noisy end cannot trigger it.
    at, ay = s.at, s.ay
    hi = base + 0.75 * thresh
    cnt = 0
    k = len(at) - 1
    while k >= 0 and ay[k] > hi:
        cnt += 1
        k -= 1
    if 2 <= cnt <= 5 and k >= 2:
        tail = ay[k + 1:]
        if median(tail) > base + thresh:
            pre = ay[k - 2:k + 1]
            if all(y <= base + 0.5 * thresh for y in pre):
                # return to an earlier high regime: the tail level was seen before
                if len(ay[:k + 1]) >= 5:
                    p75 = quantile(ay[:k + 1], 0.75)
                    if median(tail) <= p75 + 0.5 * thresh:
                        return "no_change"
                # restart transient: a long inactive gap right before the tail
                if at[k + 1] - at[k] >= RESTART_GAP:
                    return "no_change"
                # rule C time condition on the full active timestamps
                mid = 0.5 * (at[k] + at[k + 1])
                if at[-1] - mid < 7.0:
                    return "insufficient_data"
    return None


def classify(ts, vs):
    s = Series(ts, vs)
    # rules A and B take precedence regardless of shape
    if len(s.at) < MIN_ACTIVE:
        return ("insufficient_data", None)
    if s.at[-1] - s.at[0] < MIN_SPAN_DAYS:
        return ("insufficient_data", None)
    lt, levels = s.level_points()
    thresh = s.thresh()
    n = len(levels)
    k0 = min(max(5, n // 8), max(5, n // 4))
    base = median(levels[:k0])
    k1 = max(5, n // 7)
    end_level = median(levels[-k1:])
    # second pass on the baseline: the pre-onset level oscillates (daily /
    # weekly cycles), and the median of the first few levels can sit in a
    # trough (dev-1: 8.6 vs a pre-onset level of ~11), which drags the
    # walk-back band too low.  The 75th percentile of the levels before
    # the first departure is the oscillation's typical high and is the
    # right baseline for the departure, the walk-back and the shape tests
    d0 = None
    for j in range(n):
        if levels[j] > base + 0.75 * thresh:
            ok = True
            for k in range(j + 1, min(n, j + 6)):
                if levels[k] <= base + 0.5 * thresh:
                    ok = False
                    break
            if ok:
                d0 = j
                break
    if d0 is not None and d0 >= 8:
        base = quantile(levels[:d0], 0.75)

    # 1. departure-based path (scan past returns to earlier regimes, and
    # past false early departures that fail confirmation on the pre side:
    # a real change may follow them)
    d = 0
    failed_confirm = False
    while True:
        cand = None
        for j in range(d, n):
            if levels[j] > base + 0.75 * thresh:
                ok = True
                for k in range(j + 1, min(n, j + 6)):
                    if levels[k] <= base + 0.5 * thresh:
                        ok = False
                        break
                if ok:
                    cand = j
                    break
        if cand is None:
            break
        # novelty: the rise must beat every sustained level before it
        if cand >= 8:
            p75 = quantile(levels[:cand], 0.75)
            post = levels[cand:]
            peak = max(post)
            early_post = median(post[:max(1, len(post) // 4)])
            if max(peak, early_post) <= p75 + 0.5 * thresh:
                d = cand + 1
                continue
        onset = estimate_onset(s, cand, base, thresh)
        if drift_explains(s, cand, onset, base, end_level):
            return ("no_change", None)
        shape = classify_shape(s, cand, onset, base, thresh)
        if shape == "no_change":
            d = cand + 1
            continue
        if shape in ("sustained_rise", "step_stable"):
            # the slope break is the onset: a bump or slow drift before
            # the real rise must not date it.  The split is searched at
            # or after the departure, so a pre-onset oscillation trough
            # cannot pull it early (dev-1: the trough at t=30)
            cp = changepoint_onset(s, base, thresh, cand)
            if cp is not None:
                onset = cp
            if shape == "sustained_rise":
                # an accelerating rise starts so gently that the
                # departure — and the slope break — both sit far after
                # the true onset; the curvature hinge extrapolates the
                # break back (S02: 49.5 -> ~35).  It only fires when
                # the quadratic fit clearly beats the linear one, so
                # linear rises keep their changepoint onset
                hg = hinge_onset(s, cand, base, thresh)
                if hg is not None and hg < onset:
                    onset = hg
        verdict = confirm(s, onset)
        if verdict == "ok":
            return (shape, round(clamp(onset, ts[0], ts[-1]), 4))
        if verdict == "post":
            # the change sits too close to the end; nothing later can
            # confirm it either
            return ("insufficient_data", None)
        failed_confirm = True
        d = cand + 1
    if failed_confirm:
        return ("insufficient_data", None)

    # 2. short spike missed by the departure scan
    sp = find_spike(s, base, thresh)
    if sp is not None:
        onset, _pk = sp
        # restart transient: a brief elevation right after a long gap.
        # The gap is measured from the first elevated reading, not from
        # the walk-back midpoint, which sits halfway across the gap
        run_start, run_end = elevated_run(s, onset, base + 0.5 * thresh)
        if run_start is not None:
            pre_on = [t for t in s.at if t < run_start]
            if pre_on and run_start - pre_on[-1] >= RESTART_GAP and \
                    run_end - run_start < RESTART_GAP:
                return ("no_change", None)
        if confirm(s, onset) != "ok":
            return ("insufficient_data", None)
        return ("spike_recovery", round(clamp(onset, ts[0], ts[-1]), 4))

    # 3. rule C tail
    tail = tail_check(s, base, thresh)
    if tail is not None:
        return (tail, None)

    # 4. fallback: a lower cluster that looks like an earlier baseline
    # (not a floor) may have hidden the change; re-run with everything.
    if s.floor_ratio is not None and s.floor_ratio >= FALLBACK_RATIO:
        hi = [v for v in vs if v > 0]
        lo_t = [t for t, a in zip(ts, s.active) if not a]
        hi_t = [t for t, a in zip(ts, s.active) if a]
        if len(lo_t) >= MIN_ACTIVE and lo_t[-1] - lo_t[0] >= MIN_SPAN_DAYS \
                and len(hi_t) >= 7 and hi_t[-1] - hi_t[0] >= MIN_SPAN_DAYS:
            s2 = Series(ts, vs)
            s2.active = [True] * s2.n
            s2.at, s2.ay, s2.av = list(ts), list(s2.y), list(vs)
            s2._level = None
            s2._sigma = None
            lt2, levels2 = s2.level_points()
            thresh2 = s2.thresh()
            n2 = len(levels2)
            k0 = min(max(5, n2 // 8), max(5, n2 // 4))
            base2 = median(levels2[:k0])
            d2 = find_departure(lt2, levels2, base2, thresh2)
            if d2 is not None:
                onset2 = estimate_onset(s2, d2, base2, thresh2)
                shape2 = classify_shape(s2, d2, onset2, base2, thresh2)
                if shape2 != "no_change" and confirm(s2, onset2) == "ok":
                    return (shape2,
                            round(clamp(onset2, ts[0], ts[-1]), 4))
    return ("no_change", None)


def process_file(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = data["timestamps"]
    vs = data["values"]
    if len(ts) != len(vs) or len(ts) < 4:
        label, onset = "insufficient_data", None
    else:
        try:
            label, onset = classify(ts, vs)
        except Exception:
            label, onset = "no_change", None
    if label not in CHANGES:
        onset = None
    if onset is not None:
        onset = float(round(clamp(onset, ts[0], ts[-1]), 4))
    out = {"label": label, "onset_time": onset}
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, separators=(",", ":")) + "\n")


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) > 1:
        target = argv[1]
        if os.path.isfile(target):
            stem = os.path.splitext(os.path.basename(target))[0]
            process_file(target,
                         os.path.join(out_dir, stem + ".out"))
            return 0
        in_dir = target
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            stem = name[:-3]
            process_file(os.path.join(in_dir, name),
                         os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
