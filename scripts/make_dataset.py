"""Generate the 60-item simulated dataset for both ablation variants.

Usage:
    python scripts/make_dataset.py

Writes to data/simulated/hybrid/ and data/simulated/independent/.

Results note:
    Results on simulated data demonstrate that the CASCADE methodology is sound
    in principle. They do not demonstrate that real-world deepfakes exhibit these
    propagation patterns at the rate the simulation assumes. Real-world validation
    is explicit future work.
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"  # deterministic float ops


from cascade.config import MASTER_SEED, SIMULATED_DATA_DIR
from cascade.simulate import simulate_dataset

VARIANTS = ["hybrid", "independent"]
N_AUTHENTIC = 30
N_SYNTHETIC = 30

if __name__ == "__main__":
    for variant in VARIANTS:
        output_dir = SIMULATED_DATA_DIR / variant
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Generating {variant} dataset...")
        simulate_dataset(MASTER_SEED, N_AUTHENTIC, N_SYNTHETIC, variant, output_dir)
        print(f"Done: {output_dir}")
        # Verify case count
        case_dirs = [
            d
            for d in output_dir.iterdir()
            if d.is_dir() and d.name.startswith("CASE-SIM-")
        ]
        auth_count = sum(1 for d in case_dirs if "AUTH" in d.name)
        synth_count = sum(1 for d in case_dirs if "SYNTH" in d.name)
        print(f"  Authentic cases: {auth_count}")
        print(f"  Synthetic cases: {synth_count}")
        print(f"  Total:           {len(case_dirs)}")
