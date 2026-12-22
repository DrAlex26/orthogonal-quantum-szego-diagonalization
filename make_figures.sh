#!/usr/bin/env bash
# Regenerate every figure and table of the paper from the caches in results_*/.
# Figures are written next to the scripts (PDF + PNG); with --copy, the PDFs are also copied into paper/.
# Usage:  ./make_figures.sh [--copy]
set -euo pipefail
cd "$(dirname "$0")"
export UL_SIZE=large MPLBACKEND=Agg OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
mkdir -p logs

run() {  # run <log name> <script> [model]
    echo "== $2 ${3:-}"
    python3 "$2" ${3:-} > "logs/$1.log" 2>&1 || { echo "   failed, see logs/$1.log"; exit 1; }
}

run fig2             hybrid_qpe.py                       # Fig. 2 (gain of the hybrid OQSD + QPE scheme, both models)
run fig3_hubbard     main_unitary_lanczos.py   hubbard   # Fig. 3 (top)
run fig3_j1j2        main_unitary_lanczos.py   j1j2      # Fig. 3 (bottom)
run fig4_tab1        fig_moments_noiseless.py            # Fig. 4 and Table I
UL_ETA=0.99 run fig5 fig5_eta.py                figure    # Fig. 5 (eta = 0.99, from the caches of results_eta0.99/)
run fig7_hubbard     main_condition_numbers.py hubbard   # Fig. 7 (left)
run fig7_j1j2        main_condition_numbers.py j1j2      # Fig. 7 (right)
run fig8_9           window_and_eta.py                   # Figs. 8, 9 (Appendices D, E)
run fig10            gamma_vs_eta.py                     # Fig. 10
run fig11_hubbard    main_noise.py             hubbard   # Fig. 11 (top)
run fig11_j1j2       main_noise.py             j1j2      # Fig. 11 (bottom)
run fig12            lambda_vs_w0.py                     # Fig. 12

FIGS="hybrid_gain unitary_lanczos unitary_lanczos_j1j2 moments_threshold moments_shots_eta099 condition_numbers
      condition_numbers_j1j2 window_estimation readout_eta099
      gamma_vs_eta noise noise_j1j2 lambda_vs_w0"
if [[ "${1:-}" == "--copy" ]]; then
    for f in $FIGS; do cp "$f.pdf" paper/; done
    echo "PDFs copied into paper/"
fi
echo "Done. Table I is printed in logs/fig4_tab1.log, the optimal gains of Fig. 2 in logs/fig2.log."
