#!/bin/sh
# Regenerate every data figure of the paper from the results directory (a few minutes).
# The figures are written as vector PDF to paper/figs and as PNG previews to figures/preview.
# Run from the repository root:  sh figures/make_all.sh
set -e
cd "$(dirname "$0")/.."
python3 -m figures.thumbs            # evidence thumbnails of the schematics (Figs. 1 and S1)
python3 -m figures.fw_values         # values printed for the decision inset of Fig. 1
for f in fig_curve fig_active fig_delay fig_ros \
         fig_signature fig_real_case fig_gan fig_design fig_vision fig_synth fig_scarcity fig_efe; do
  echo "   $f"; python3 -m figures.$f
done
# fig_curve Fig. 2, fig_active Fig. 3, fig_delay Fig. 4, fig_ros Fig. 5, fig_signature Fig. S2, fig_real_case Fig. S3 (needs the
# RflyMAD evidence), fig_gan Sec. S5-B, fig_design Sec. S5-C, fig_vision Fig. S4, fig_synth Fig. S5, fig_scarcity Fig. S6,
# fig_efe Fig. S7.
# Chinese versions of Figs. 2 to 5 for the thesis chapter (typeset by XeLaTeX, written to figures/zh):
#   for f in fig_curve fig_active fig_delay fig_ros; do GAAIF_LANG=zh python3 -m figures.$f; done
