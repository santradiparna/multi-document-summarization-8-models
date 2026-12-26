"""SAGE-MDS RL, the proposed three-agent model: packing agent, cross-document aggregation, Flan-T5 tuned with RL.

The model itself is in sage_mds/, one file per module. This file runs it like the other seven models:

  python models/sage_mds_rl.py newssumm              writes outputs/newssumm/predictions/SAGE_MDS_RL.jsonl
  python models/sage_mds_rl.py newssumm --sft        the control before reinforcement learning (SAGE_SFT.jsonl)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sage_mds.__main__ import shared, summarize  # noqa: E402

if __name__ == "__main__":
    names = [a for a in sys.argv[1:] if a != "--sft"]
    if not names or "--help" in names:
        print(__doc__)
        sys.exit(0 if names else 1)
    for d in names:
        shared(d)
        summarize("sft" if "--sft" in sys.argv else "rl", d)
