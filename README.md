# Vibration trend classifier

Classifies a vibration sensor series into `sustained_rise`, `step_stable`,
`spike_recovery`, `no_change`, or `insufficient_data`, and estimates the
onset time of a confirmed change.

Method: separate active readings from low inactive-floor readings (largest
log-value gap), drop isolated sensor glitches, estimate the baseline from
the early series, scan for a sustained departure (time-binned and raw
3-day windows, verified against a cycle peak), then classify the shape
(rise / step / spike) from the post-onset level trajectory. Slow rises get
their onset back-extrapolated to the baseline. Rules A/B/C for
`insufficient_data` are applied as specified.

## Run

```sh
python3 main.py   # reads $MAKEFUN_INPUT_DIR/*.in (default /input),
                  # writes $MAKEFUN_OUTPUT_DIR/*.out (default /output)
```

Python 3.13, standard library only. Deterministic; ~0.4 s for a
30,000-reading case (cap 1.2 s).
