import glob
import json
import math
import os
from bisect import bisect_left


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def pct(xs, q):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    i = int(q * (n - 1))
    return s[min(n - 1, max(0, i))]


def solve(ts, vs):
    n = len(ts)
    ly = [math.log(x) for x in vs]
    # --- floor split: largest gap between consecutive sorted log values ---
    srt = sorted(ly)
    gap = 0.0
    cut = 0.0
    for a, b in zip(srt, srt[1:]):
        if b - a > gap:
            gap = b - a
            cut = 0.5 * (a + b)
    active = [True] * n
    if gap >= 0.4:
        lo = [i for i in range(n) if ly[i] < cut]
        hi = [i for i in range(n) if ly[i] >= cut]
        if lo and hi:
            low_last = max(ts[i] for i in lo)
            high_first = min(ts[i] for i in hi)
            contiguous = low_last < high_first
            ratio = median([ly[i] for i in hi]) - median([ly[i] for i in lo])
            hi_span = max(ts[i] for i in hi) - min(ts[i] for i in hi)
            # a start-contiguous low cluster with a modest ratio and a
            # long high span looks like a genuine pre-change regime, not
            # a floor. a small high cluster is an excursion (glitch,
            # spike, tail), not the active series: leave the split off.
            if contiguous and ratio < 2.08 and hi_span >= 14 and len(hi) >= 7:
                pass
            elif len(hi) < 7 or hi_span < 1.0 or len(hi) < 0.20 * n:
                pass
            else:
                for i in lo:
                    active[i] = False
    at = [ts[i] for i in range(n) if active[i]]
    ay = [ly[i] for i in range(n) if active[i]]
    m = len(at)
    # --- rules A / B (glitches still count as active) ---
    if m < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14:
        return "insufficient_data", None
    # --- glitch removal: deviates from both neighbours, neighbours agree ---
    keep = [True] * m
    for i in range(m):
        pre = ay[max(0, i - 3):i]
        post = ay[i + 1:min(m, i + 4)]
        if len(pre) >= 2 and len(post) >= 2:
            mp = median(pre)
            mq = median(post)
            if abs(ay[i] - mp) > 1.0 and abs(ay[i] - mq) > 1.0 and abs(mp - mq) < 0.5:
                keep[i] = False
    ct = [at[i] for i in range(m) if keep[i]]
    cy = [ay[i] for i in range(m) if keep[i]]
    if len(ct) < 4:
        return "insufficient_data", None
    span = ct[-1] - ct[0]
    # --- time bins ---
    nb = 9 if span <= 135 else max(9, min(30, int(span / 15)))
    width = span / nb
    bins = []
    for b in range(nb):
        lo = ct[0] + b * width
        hi = lo + width if b < nb - 1 else ct[-1] + 1e-9
        i0 = bisect_left(ct, lo)
        i1 = bisect_left(ct, hi)
        seg = cy[i0:i1]
        if seg:
            bins.append((lo, hi, median(seg), pct(seg, 0.75), len(seg)))
    if len(bins) < 2:
        return "no_change", None
    # bins with very few readings are too noisy to trigger or anchor on
    good = [bk for bk in bins if bk[4] >= 3]
    scan_bins = good if len(good) >= 2 else bins
    # --- baseline: raw median over the first 15% of the span, then the
    # bin medians in the first 25% that agree with it (a bin that already
    # sits far above the raw baseline is post-change, not baseline) ---
    raw_cut = ct[0] + 0.15 * span
    raw_early = [cy[j] for j in range(len(ct)) if ct[j] < raw_cut]
    if len(raw_early) < 6:
        raw_early = cy[:6]
    raw_b0 = median(raw_early)
    base_cut = ct[0] + 0.25 * span
    early = [bk for bk in scan_bins if bk[0] < base_cut and bk[2] < raw_b0 + 0.30]
    if len(early) >= 2:
        base_levels = [bk[2] for bk in early]
        b0 = median(base_levels)
        spread = max(base_levels) - min(base_levels)
    else:
        b0 = raw_b0
        spread = 0.05
    thr = max(0.12, 1.5 * spread)
    dep_level = b0 + thr
    # --- candidate departures ---
    cands = []
    for bk in scan_bins:
        if bk[0] < base_cut:
            continue
        if bk[3] > dep_level:
            on = _refine_onset(ct, cy, at, dep_level, bk[0] - width, bk[1])
            if on is not None:
                cands.append(on)
    # raw scan: first reading of a 3-day window whose median is elevated
    i = 0
    while i < len(ct):
        i1 = bisect_left(ct, ct[i] + 3.0)
        w = cy[i:i1]
        if len(w) >= 3 and median(w) > dep_level:
            on = _refine_onset(ct, cy, at, dep_level, ct[i] - 1.0, ct[i] + 3.0)
            if on is not None:
                cands.append(on)
            # skip past this elevated run
            j = i
            while j < len(ct):
                j1 = bisect_left(ct, ct[j] + 3.0)
                w2 = cy[j:j1]
                if len(w2) >= 3 and median(w2) > dep_level:
                    j += 1
                else:
                    break
            i = max(j, i + 1)
        else:
            i += 1
    cands = sorted(set(round(c, 4) for c in cands))
    # de-duplicate candidates closer than 2 days, keeping the earliest
    ded = []
    for c in cands:
        if not ded or c - ded[-1] > 2.0:
            ded.append(c)
    for onset in ded:
        if not _verify(ct, cy, onset, dep_level, b0):
            continue
        label, onset2 = _finish(at, ct, cy, onset, b0, dep_level)
        if label is not None:
            return label, onset2
    # no verified departure: gradual rise, rule C, or no change
    late = [bk[2] for bk in scan_bins[-2:]]
    if late and median(late) - b0 > 0.4:
        return _rise_kink(at, ct, cy, b0)
    if _rule_c(at, ct, cy):
        return "insufficient_data", None
    return "no_change", None


def _prev_input(at, t):
    """Last input (active) timestamp strictly before t, or t itself."""
    lo, hi = 0, len(at)
    while lo < hi:
        mid = (lo + hi) // 2
        if at[mid] < t:
            lo = mid + 1
        else:
            hi = mid
    return at[lo - 1] if lo > 0 else t


def _next_input(at, t):
    """First input (active) timestamp strictly after t, or t itself."""
    lo, hi = 0, len(at)
    while lo < hi:
        mid = (lo + hi) // 2
        if at[mid] <= t:
            lo = mid + 1
        else:
            hi = mid
    return at[lo] if lo < len(at) else t


def _refine_onset(ct, cy, at, dep_level, t_lo, t_hi):
    """First sustained departure inside [t_lo, t_hi]: the first reading
    whose next three have a median above dep_level. The onset is the
    midpoint of the adjacent input readings bracketing the transition:
    if that reading is itself elevated, the transition is before it;
    if not, the transition is between it and the next reading. Using
    the input series (not the clean one) keeps the onset out of the
    middle of a floor gap."""
    start = bisect_left(ct, t_lo)
    for i in range(start, len(ct)):
        if ct[i] > t_hi:
            break
        if i + 2 >= len(ct):
            break
        if median(cy[i:i + 3]) > dep_level:
            if cy[i] > dep_level:
                return 0.5 * (_prev_input(at, ct[i]) + ct[i])
            if i + 1 < len(ct):
                return 0.5 * (ct[i] + _next_input(at, ct[i]))
            return ct[i]
    return None


def _win_med(ct, cy, t0, t1, min_n=3):
    i0 = bisect_left(ct, t0)
    i1 = bisect_left(ct, t1)
    seg = cy[i0:i1]
    if len(seg) < min_n:
        return None
    return median(seg)


def _verify(ct, cy, onset, dep_level, b0):
    """A candidate onset is real if the level stays up right after it
    (step / rise), or if it is a strong multi-day elevation that then
    recovers (spike). A cycle peak fails: it does not stay up, and its
    peak is not strong enough to count as a spike."""
    e3 = _win_med(ct, cy, onset, onset + 3.0)
    if e3 is None:
        seg = [y for t, y in zip(ct, cy) if t >= onset][:4]
        e3 = median(seg) if len(seg) >= 3 else None
    if e3 is None:
        return True
    if e3 <= dep_level:
        return False
    # sustained path: still up a few days later, and still up 10-25
    # days later (a cycle peak is back down by then)
    sustained = False
    e7 = _win_med(ct, cy, onset + 3.0, onset + 10.0)
    if e7 is None:
        seg = [y for t, y in zip(ct, cy) if t >= onset + 3.0][:5]
        e7 = median(seg) if len(seg) >= 3 else None
    if e7 is not None and e7 > dep_level:
        dip = len([y for t, y in zip(ct, cy)
                   if onset <= t < onset + 7.0 and y < b0])
        if dip <= 3:
            late_med = _win_med(ct, cy, onset + 10.0, onset + 25.0)
            if late_med is None:
                seg = [y for t, y in zip(ct, cy) if t >= onset + 10.0][:5]
                late_med = median(seg) if len(seg) >= 3 else None
            if late_med is None or late_med > dep_level:
                sustained = True
    if sustained:
        return True
    # short elevation: accept only as a spike (strong peak, multi-day,
    # then recovered)
    peak = None
    i0 = bisect_left(ct, onset)
    i1 = bisect_left(ct, onset + 10.0)
    for i in range(i0, i1):
        j1 = bisect_left(ct, ct[i] + 3.0)
        w = cy[i:j1]
        if len(w) >= 3:
            v = median(w)
            if peak is None or v > peak:
                peak = v
    if peak is None or peak <= dep_level + 0.10:
        return False
    n_up = len([y for t, y in zip(ct, cy)
                if onset <= t < onset + 10.0 and y > dep_level])
    if n_up < 3:
        return False
    rec = _win_med(ct, cy, onset + 10.0, onset + 25.0)
    if rec is None:
        seg = [y for t, y in zip(ct, cy) if t >= onset + 10.0][:5]
        rec = median(seg) if len(seg) >= 3 else None
    if rec is None or rec >= dep_level:
        return False
    # a real recovery stays clean: a recurring cycle keeps throwing
    # strong peaks after the onset, a spike does not
    rec_seg = [y for t, y in zip(ct, cy) if onset + 10.0 <= t < onset + 25.0]
    if len(rec_seg) < 3:
        rec_seg = [y for t, y in zip(ct, cy) if t >= onset + 10.0][:5]
    if len(rec_seg) >= 3 and pct(rec_seg, 0.9) >= dep_level + 0.10:
        return False
    return True


def _finish(at, ct, cy, onset, b0, dep_level):
    """Confirmation requirements, then shape classification. Returns
    (label, onset) or (None, None) if this candidate cannot be used
    (the caller then tries the next candidate)."""
    pre_ts = [x for x in at if x < onset]
    post_ts = [x for x in at if x >= onset]
    pre_n = len(pre_ts)
    # spans are measured from the onset: the pre group runs from its
    # first reading up to the onset, the post group from the onset to
    # its last reading (a gap just before the first post reading does
    # not shrink the post span)
    pre_span = onset - pre_ts[0] if pre_ts else 0.0
    post_n = len(post_ts)
    post_span = post_ts[-1] - onset if post_ts else 0.0
    if pre_n < 6 or pre_span < 10 or post_n < 7 or post_span < 14:
        return None, None
    label = _classify(ct, cy, onset, b0)
    if label == "sustained_rise":
        kink = _extrap_kink(at, ct, cy, onset, b0, dep_level)
        if kink is not None and abs(kink - onset) >= 1.0:
            pre2 = [x for x in at if x < kink]
            post2 = [x for x in at if x >= kink]
            if (len(pre2) >= 6 and len(post2) >= 7
                    and len(pre2) >= 2 and kink - pre2[0] >= 10
                    and len(post2) >= 2 and post2[-1] - kink >= 14):
                onset = kink
    return label, round(onset, 4)


def _rule_c(at, ct, cy):
    # Rule C: a clear upward departure only at the very end, with 2-5
    # elevated active readings after excluding glitches, and the last
    # active time minus the midpoint between the last pre-departure
    # active time and the first elevated tail time under 7 days.
    # A restart transient, a return to an earlier high regime, or a lone
    # glitch does not trigger C. Time calculations use the full active
    # timestamps (before glitch removal).
    if len(ct) < 8:
        return False
    base = median(cy[:max(6, int(0.75 * len(cy)))])
    tail = []
    for i in range(len(ct) - 1, -1, -1):
        if cy[i] > base + 0.20:
            tail.append(i)
        else:
            break
    tail = tail[::-1]
    if not (2 <= len(tail) <= 5) or tail[0] == 0:
        return False
    vals = [cy[i] for i in tail]
    if median(vals) < base + 0.30:
        return False
    first_tail_t = ct[tail[0]]
    prev = [x for x in at if x < first_tail_t]
    last_pre = prev[-1] if prev else first_tail_t
    if at[-1] - 0.5 * (last_pre + first_tail_t) >= 7:
        return False
    # not a decaying restart transient: tail must not fall away
    if vals[-1] < vals[0] - 0.20:
        return False
    # not a return to an earlier high regime: only windows that end
    # before the tail starts count (windows overlapping the tail would
    # match the tail itself)
    tlevel = median(vals)
    for j in range(max(0, tail[0] - 4)):
        w = cy[j:j + 5]
        if len(w) >= 5 and abs(median(w) - tlevel) < 0.15:
            return False
    return True


def _classify(ct, cy, onset, b0):
    post = [(t, y) for t, y in zip(ct, cy) if t >= onset]
    pre = [y for t, y in zip(ct, cy) if t < onset]
    base = median(pre) if pre else b0
    if len(post) < 7:
        return "no_change"
    # rolling 3-day median peak over the post period
    peak = None
    pt = [t for t, _ in post]
    for i in range(len(post)):
        j1 = bisect_left(pt, pt[i] + 3.0)
        w = [y for _, y in post[i:j1]]
        if len(w) >= 3:
            v = median(w)
            if peak is None or v > peak:
                peak = v
    if peak is None:
        peak = max(y for _, y in post)
    # a short spike's peak is diluted by a 3-day median, so also
    # consider the 2nd-largest post reading (a lone glitch cannot
    # inflate it, but a 2-reading spike peak can)
    post_ys = sorted(y for _, y in post)
    if len(post_ys) >= 2 and post_ys[-2] > peak:
        peak = post_ys[-2]
    # late level: last 20% of the post time span
    t0 = post[0][0]
    t1 = post[-1][0]
    late = [y for (t, y) in post if t >= t1 - 0.2 * (t1 - t0)]
    late_level = median(late) if late else post[-1][1]
    # early-post level: the readings a few days after the onset (a
    # window right at the onset can still hold pre-transition readings
    # when the onset estimate is a little early)
    early = [y for (t, y) in post if onset + 3.0 <= t < onset + 10.0]
    if len(early) < 3:
        early = [y for (t, y) in post if t <= t0 + 0.2 * (t1 - t0)]
    early_level = median(early) if early else post[0][1]
    # spike: peak well above base, late level mostly recovered
    if peak - base > 0.4 and late_level - base < 0.5 * (peak - base):
        return "spike_recovery"
    # rise: late level still well above early-post level
    if late_level - early_level > 0.30:
        return "sustained_rise"
    # slope check as a second rise signal
    if len(post) >= 10:
        xs = [t for t, _ in post]
        ys = [y for _, y in post]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        den = sum((x - mx) ** 2 for x in xs)
        if den > 0:
            slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
            if slope * (t1 - t0) > 0.45 and late_level - early_level > 0.15:
                return "sustained_rise"
    return "step_stable"


def _extrap_kink(at, ct, cy, onset, b0, dep_level):
    """A slow rise crosses the departure level days after it starts, so
    the threshold-crossing onset is late. Fit a line to the log values
    just after the onset and extrapolate it back: to the level halfway
    between the baseline and the departure level, or all the way to
    the baseline when the rise is so slow that the crossing sits more
    than 8 days behind the start. The correction is capped (5 days,
    20 for the very-slow case): a larger one means the fit is not
    describing a steady rise, and the crossing onset is safer.
    Returns the snapped onset, or None if no correction applies."""
    xs = [t for t in ct if onset <= t < onset + 20.0]
    ys = [y for t, y in zip(ct, cy) if onset <= t < onset + 20.0]
    if len(xs) < 5:
        xs = [t for t in ct if onset <= t < onset + 30.0]
        ys = [y for t, y in zip(ct, cy) if onset <= t < onset + 30.0]
    if len(xs) < 5:
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    if slope <= 0:
        return None
    thr = dep_level - b0
    if thr / slope > 8.0:
        # very slow rise: the threshold crossing sits far behind the
        # start, so extrapolate all the way back to the baseline
        target = b0
        cap = 20.0
    else:
        target = b0 + 0.5 * thr
        cap = 5.0
    lvl = my + slope * (onset - mx)
    if lvl <= target:
        return None
    t_cross = onset - (lvl - target) / slope
    if onset - t_cross > cap:
        t_cross = onset - cap
    j = next((i for i in range(len(at)) if at[i] >= t_cross), len(at) - 1)
    if j == 0:
        return at[0]
    return 0.5 * (at[j - 1] + at[j])


def _slope_kink(at, ct, cy):
    """Where the rise starts: the time where the local slope jumps.
    For each candidate tau, fit a line to the 14 days before tau and
    one to the 14 days after; the score is post-slope minus pre-slope.
    A 14-day window averages out the 7-day cycle. Prefix sums make
    each slope O(1)."""
    m = len(ct)
    if m < 20:
        return None
    # prefix sums of 1, t, t^2, y, t*y
    pt = [0.0] * (m + 1)
    pt2 = [0.0] * (m + 1)
    py = [0.0] * (m + 1)
    pty = [0.0] * (m + 1)
    for i in range(m):
        t = ct[i]
        y = cy[i]
        pt[i + 1] = pt[i] + t
        pt2[i + 1] = pt2[i] + t * t
        py[i + 1] = py[i] + y
        pty[i + 1] = pty[i] + t * y

    def slope(a, b):
        # least-squares slope of the readings with a <= t < b
        lo, hi = 0, m
        while lo < hi:
            mid = (lo + hi) // 2
            if ct[mid] < a:
                lo = mid + 1
            else:
                hi = mid
        i0 = lo
        lo, hi = 0, m
        while lo < hi:
            mid = (lo + hi) // 2
            if ct[mid] < b:
                lo = mid + 1
            else:
                hi = mid
        i1 = lo
        cnt = i1 - i0
        if cnt < 4:
            return None
        st = pt[i1] - pt[i0]
        stt = pt2[i1] - pt2[i0]
        sy = py[i1] - py[i0]
        sty = pty[i1] - pty[i0]
        den = cnt * stt - st * st
        if den <= 1e-12:
            return None
        return (cnt * sty - st * sy) / den

    lo_t = ct[0] + 14.0
    hi_t = ct[-1] - 14.0
    if hi_t <= lo_t:
        return None
    w = 14.0
    # coarse grid over the span, capped at ~200 candidates
    ngrid = 200
    best = None
    for g in range(ngrid + 1):
        tau = lo_t + (hi_t - lo_t) * g / ngrid
        s_pre = slope(tau - w, tau)
        s_post = slope(tau, tau + w)
        if s_pre is None or s_post is None or s_post <= 0:
            continue
        score = s_post - s_pre
        if best is None or score > best[0]:
            best = (score, tau)
    if best is None or best[0] <= 0.005:
        return None
    # fine grid around the coarse best
    tau0 = best[1]
    t = tau0 - 2.0
    while t <= tau0 + 2.0:
        if lo_t <= t <= hi_t:
            s_pre = slope(t - w, t)
            s_post = slope(t, t + w)
            if s_pre is not None and s_post is not None and s_post > 0:
                if s_post - s_pre > best[0]:
                    best = (s_post - s_pre, t)
        t += 0.25
    # snap to the bracketing pair in the input (active) series
    tau = best[1]
    j = next((i for i in range(len(at)) if at[i] >= tau), len(at) - 1)
    if j == 0:
        return at[0]
    return 0.5 * (at[j - 1] + at[j])


def _rise_kink(at, ct, cy, b0):
    # no abrupt departure, but the late level is far above baseline:
    # use the slope-change detector on the clean series.
    tau = _slope_kink(at, ct, cy)
    if tau is None:
        return "no_change", None
    return "sustained_rise", round(tau, 4)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    files = sorted(glob.glob(os.path.join(in_dir, "*.in")))
    os.makedirs(out_dir, exist_ok=True)
    for path in files:
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            label, onset = solve(data["timestamps"], data["values"])
        except Exception:
            label, onset = "insufficient_data", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
