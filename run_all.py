"""run_all.py - runs every analysis in order and regenerates all result figures."""
import subprocess, sys

SCRIPTS = [
    ("Baseline vs cooperative braking (ideal link)", "baseline_vs_cooperative.py"),
    ("Latency and packet-loss tolerance",            "latency_loss_analysis.py"),
    ("Message layer validation and repeated warnings", "message_layer_check.py"),
    ("5.9 GHz channel model",                        "channel_model_analysis.py"),
    ("Traffic density and interference",             "traffic_density_analysis.py"),
    ("Technology comparison (802.11p, NR-V2X, VLC)",  "technology_comparison.py"),
    ("Robustness across gap and speed",              "scenario_sweep.py"),
    ("Safety envelope (key result)",                 "safety_envelope.py"),
]


def run_scripts(quiet=False):
    for title, script in SCRIPTS:
        print(f"\n{'=' * 70}\n{title}  ->  {script}\n{'=' * 70}", flush=True)
        subprocess.run([sys.executable, script], check=True,
                       stdout=subprocess.DEVNULL if quiet else None)


if __name__ == "__main__":
    run_scripts()
    print("\nAll done. Run  python demo_animation.py  for the interactive demo.")