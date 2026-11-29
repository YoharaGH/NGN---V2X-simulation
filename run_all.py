"""run_all.py - runs every analysis in order and regenerates all result figures."""
import subprocess, sys

SCRIPTS = [
    ("1-2  Baseline vs cooperative braking (ideal link)", "baseline_vs_cooperative.py"),
    ("3    Latency and packet-loss tolerance",            "latency_loss_analysis.py"),
    ("4    5.9 GHz channel model",                        "channel_model_analysis.py"),
    ("5    Traffic density and interference",             "traffic_density_analysis.py"),
    ("6    Safety envelope (key result)",                 "safety_envelope.py"),
]
for title, script in SCRIPTS:
    print(f"\n{'=' * 70}\n{title}  ->  {script}\n{'=' * 70}")
    subprocess.run([sys.executable, script], check=True)
print("\nAll done. Run  python demo_animation.py  for the interactive demo.")