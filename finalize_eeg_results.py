"""Finalize EEG results: compute statistics and generate plots from batch data.

Uses the pre-computed exponents from eeg_batch_progress.json
and runs the model sweep, shuffle control, and plot generation.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eeg_validation import (
    STAGE_ORDER, STAGE_LABELS, FS_EEG_HZ,
    compute_model_regime_sweep, shuffle_control,
    subject_consistency_ratio, compare_spectral_exponent,
    save_fig, spearman_with_ci
)

PROGRESS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'eeg_batch_progress.json')

def main():
    # Load batch results
    with open(PROGRESS_FILE, 'r') as f:
        progress = json.load(f)

    n_with_all = len(progress['subjects_with_all_stages'])
    print(f"=== Finalizing EEG Results (N={n_with_all} subjects with all stages) ===")

    # Build exponents dict - batch keys already match STAGE_ORDER
    exponents = {}
    for stage in STAGE_ORDER:
        if stage in progress['exponents_by_stage']:
            exponents[stage] = np.array(progress['exponents_by_stage'][stage])

    # Print results
    print("\nSpectral Exponents:")
    for stage in STAGE_ORDER:
        if stage in exponents and len(exponents[stage]) > 0:
            arr = exponents[stage]
            print(f"  {STAGE_LABELS.get(stage, stage):12s}: "
                  f"alpha = {np.mean(arr):.3f} +/- {np.std(arr)/np.sqrt(len(arr)):.3f} "
                  f"(N={len(arr)})")

    # Subject-level consistency
    consistency = subject_consistency_ratio(exponents)
    print(f"\nSubject consistency: {consistency['n_consistent']}/"
          f"{consistency['n_total']} ({consistency['ratio']*100:.1f}%) Wake < Deep Sleep")

    # Build eeg_spectral dict for plotting
    eeg_spectral = {
        'exponents': exponents,
        'subject_ids': list(range(n_with_all)),
        'n_subjects': n_with_all,
    }

    # Model regime sweep - use hardcoded results from previous run to save time
    # These values are deterministic (seed=42 in compute_model_regime_sweep)
    MODEL_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                'model_regime_cache.json')
    if os.path.exists(MODEL_CACHE):
        print("\n--- Model Regime Sweep (CACHED) ---")
        with open(MODEL_CACHE, 'r') as f:
            model_results = json.load(f)
        # Convert lists back to numpy arrays
        for key in model_results:
            for subkey in model_results[key]:
                if isinstance(model_results[key][subkey], list):
                    model_results[key][subkey] = np.array(model_results[key][subkey])
        print("  Loaded from cache")
    else:
        print("\n--- Model Regime Sweep ---")
        t0 = time.time()
        model_results = compute_model_regime_sweep(n_seeds=10)
        print(f"  Duration: {time.time()-t0:.1f}s")
        # Cache for future runs (JSON-safe, recursive conversion)
        def to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.floating, np.integer)):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, (list, tuple)):
                return [to_serializable(v) for v in obj]
            return obj
        with open(MODEL_CACHE, 'w') as f:
            json.dump(to_serializable(model_results), f, indent=2)
        print("  Cached for future runs")

    # Shuffle control
    print("\n--- Shuffle Control (1000 permutations) ---")
    t0 = time.time()
    shuffle = shuffle_control(exponents, n_shuffles=1000)
    print(f"  Observed rho = {shuffle['observed_rho']:.3f}")
    print(f"  Shuffle p = {shuffle['p_value']:.4f}")
    print(f"  Duration: {time.time()-t0:.1f}s")

    # Spearman with CI (convert to numpy arrays for indexing)
    stage_order_vals = np.arange(len(STAGE_ORDER))
    stage_means = np.array([np.mean(exponents[s]) for s in STAGE_ORDER])
    sp_result = spearman_with_ci(stage_order_vals, stage_means)
    rho = sp_result['r']
    p_spearman = sp_result['p']
    ci_low = sp_result['ci_low']
    ci_high = sp_result['ci_high']
    print(f"\n  Spearman rho = {rho:.3f} (95% CI: [{ci_low:.3f}, {ci_high:.3f}])")
    print(f"  Spearman p = {p_spearman:.4f}")

    # Generate plots
    print("\n--- Generating Plots ---")
    fig1 = compare_spectral_exponent(
        eeg_spectral, model_results,
        shuffle_results=shuffle,
        consistency=consistency)
    save_fig(fig1, 'V2_eeg_spectral_comparison.png')
    print("  Saved: V2_eeg_spectral_comparison.png")

    # Summary for paper
    print("\n" + "=" * 70)
    print("PAPER VALUES (copy to LaTeX):")
    print("=" * 70)
    print(f"N_subjects_with_all_stages = {n_with_all}")
    print(f"N_subjects_total = {len(progress['completed_subjects'])}")
    for stage in STAGE_ORDER:
        arr = exponents[stage]
        label = STAGE_LABELS.get(stage, stage)
        print(f"  {label}: alpha = {np.mean(arr):.2f} +/- {np.std(arr)/np.sqrt(len(arr)):.2f}")
    print(f"Consistency: {consistency['n_consistent']}/{consistency['n_total']} "
          f"({consistency['ratio']*100:.0f}%)")
    print(f"Shuffle: rho={shuffle['observed_rho']:.2f}, p={shuffle['p_value']:.4f}")
    print(f"Spearman: rho={rho:.2f}, p={p_spearman:.4f}")
    print("=" * 70)

    return {
        'eeg_spectral': eeg_spectral,
        'model_results': model_results,
        'shuffle': shuffle,
        'consistency': consistency,
        'spearman': {'rho': rho, 'p': p_spearman, 'ci_low': ci_low, 'ci_high': ci_high},
    }


if __name__ == "__main__":
    results = main()
