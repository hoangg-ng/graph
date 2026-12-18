"""Baselines: code to reproduce the compared methods inside our backbone (MAGE / SlimMAGE).

  pca.py     PCA embedding (Wang et al., arXiv 2411.11448)
  scpt.py    SCPT, spatial contrastive pre-training (Prabowo et al., DMKD 2024)
  cini.py    learned embedding + clustering regulariser (Cini et al., NeurIPS 2023)
  eac.py     low-rank input prompt (EAC, Chen & Liang, ICLR 2025)
  scsamg.py  support-conditioned meta-graph learning, FO-MAML (SC-SAMG, Wang et al., Sensors 2026)

MAGE's own learned embedding (`--identity learned`) is part of the official MAGE code. Every baseline is selected with
train.py --identity {pca, scpt, cini, eac, scsamg, learned}; all receive the same live readings and the same stored
history window of a new sensor as NRSI (protocol.history_window).
"""
