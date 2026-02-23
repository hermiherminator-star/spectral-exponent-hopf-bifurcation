"""Batch EEG processing for N=153 subjects with incremental save.

Processes subjects one by one, saving progress after each batch.
Can be resumed if interrupted - already processed subjects are skipped.

Uses the SAME pipeline as compute_eeg_spectral_per_subject() to ensure
identical results. The key difference is incremental save.
"""
import sys, os, json, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROGRESS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'eeg_batch_progress.json')
N_SUBJECTS = 153
BATCH_SIZE = 5  # Save progress every N subjects
MIN_EPOCHS = 5  # Minimum epochs per stage to include subject

def load_progress():
    """Load previously computed results."""
    default = {'completed_subjects': [], 'exponents_by_stage': {},
               'subjects_with_all_stages': []}
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, 'r') as f:
                data = json.load(f)
            # Ensure all expected keys exist
            for key in default:
                if key not in data:
                    data[key] = default[key]
            return data
        except (json.JSONDecodeError, IOError):
            pass
    return default

def save_progress(progress):
    """Save current progress to disk."""
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2)

def main():
    from eeg_validation import (
        load_sleep_edf, compute_welch_psd, robust_spectral_fit,
        FS_EEG_HZ, STAGE_ORDER, STAGE_LABELS, FIT_F_MIN, FIT_F_MAX
    )

    progress = load_progress()
    completed = set(progress['completed_subjects'])

    print(f"=== EEG Batch Processing: N={N_SUBJECTS} ===")
    print(f"Already completed: {len(completed)} subjects")
    print(f"Remaining: {N_SUBJECTS - len(completed)} subjects")

    # Determine which subjects still need processing
    remaining = [i for i in range(N_SUBJECTS) if i not in completed]

    if not remaining:
        print("All subjects already processed!")
    else:
        # Process remaining subjects in batches
        for batch_start in range(0, len(remaining), BATCH_SIZE):
            batch = remaining[batch_start:batch_start + BATCH_SIZE]
            print(f"\n--- Batch: subjects {batch[0]}-{batch[-1]} "
                  f"({batch_start+1}-{min(batch_start+BATCH_SIZE, len(remaining))}"
                  f" of {len(remaining)} remaining) ---")

            for subj_idx in batch:
                t0 = time.time()
                try:
                    # Load single subject
                    eeg_data = load_sleep_edf(subjects=[subj_idx])
                    if not eeg_data or subj_idx not in eeg_data:
                        print(f"  Subject {subj_idx}: SKIPPED (no data)")
                        progress['completed_subjects'].append(subj_idx)
                        completed.add(subj_idx)
                        continue

                    subj_data = eeg_data[subj_idx]

                    # Check if subject has all stages with min_epochs
                    subj_has_all = True
                    subj_exponents = {}

                    for stage in STAGE_ORDER:
                        epochs = subj_data.get(stage, [])
                        if len(epochs) < MIN_EPOCHS:
                            subj_has_all = False
                            break

                        # Average Welch PSD over epochs (within subject)
                        psds = []
                        for epoch in epochs:
                            freq, psd = compute_welch_psd(epoch, FS_EEG_HZ)
                            psds.append(psd)

                        mean_psd = np.mean(psds, axis=0)

                        # Fit spectral exponent using SHARED pipeline
                        fit_result = robust_spectral_fit(freq, mean_psd,
                                                         f_min=FIT_F_MIN,
                                                         f_max=FIT_F_MAX)
                        subj_exponents[stage] = fit_result['alpha']

                    # Record results
                    if subj_has_all:
                        for stage in STAGE_ORDER:
                            if stage not in progress['exponents_by_stage']:
                                progress['exponents_by_stage'][stage] = []
                            progress['exponents_by_stage'][stage].append(
                                subj_exponents[stage])
                        progress['subjects_with_all_stages'].append(subj_idx)

                    progress['completed_subjects'].append(subj_idx)
                    completed.add(subj_idx)
                    dt = time.time() - t0

                    stage_info = "ALL stages" if subj_has_all else "incomplete"
                    n_epochs_str = ", ".join(
                        f"{STAGE_LABELS.get(s,s)[:1]}={len(subj_data.get(s,[]))}"
                        for s in STAGE_ORDER)
                    print(f"  Subject {subj_idx}: OK ({stage_info}, "
                          f"{n_epochs_str}, {dt:.1f}s)")

                except Exception as e:
                    print(f"  Subject {subj_idx}: ERROR - {e}")
                    import traceback
                    traceback.print_exc()
                    # Still mark as completed to avoid retrying
                    progress['completed_subjects'].append(subj_idx)
                    completed.add(subj_idx)
                    continue

            # Save after each batch
            save_progress(progress)
            n_with_all = len(progress['subjects_with_all_stages'])
            print(f"  Progress saved: {len(completed)}/{N_SUBJECTS} processed, "
                  f"{n_with_all} with all stages")

    # Final summary
    n_with_all = len(progress['subjects_with_all_stages'])
    print(f"\n{'='*70}")
    print(f"COMPLETED: {len(completed)}/{N_SUBJECTS} subjects processed")
    print(f"Subjects with all stages: {n_with_all}")
    print(f"{'='*70}")

    for stage in STAGE_ORDER:
        exps = progress['exponents_by_stage'].get(stage, [])
        if exps:
            arr = np.array(exps)
            print(f"  {STAGE_LABELS.get(stage, stage):12s}: "
                  f"alpha = {np.mean(arr):.3f} +/- {np.std(arr)/np.sqrt(len(arr)):.3f} "
                  f"(N={len(arr)})")

    # Consistency check
    wake_key = 'Sleep stage W'
    deep_key = 'Sleep stage 3/4'
    if wake_key in progress['exponents_by_stage'] and deep_key in progress['exponents_by_stage']:
        wake_exps = progress['exponents_by_stage'][wake_key]
        deep_exps = progress['exponents_by_stage'][deep_key]
        n_both = min(len(wake_exps), len(deep_exps))
        n_consistent = sum(1 for i in range(n_both) if wake_exps[i] < deep_exps[i])
        print(f"\n  Subject consistency: {n_consistent}/{n_both} "
              f"({100*n_consistent/n_both:.1f}%) Wake < Deep Sleep")

    save_progress(progress)
    print(f"\nProgress saved to: {PROGRESS_FILE}")
    return progress


if __name__ == "__main__":
    main()
