import argparse
import sys
import warnings

warnings.filterwarnings("ignore", message="Mean of empty slice")


def main():
    p = argparse.ArgumentParser(prog="aegis_fed", description="Federated ransomware detection with a permissioned ledger")
    p.add_argument("command", choices=["demo", "experiments", "charts"])
    p.add_argument("--sector", choices=["finance", "healthcare"], default="finance")
    a = p.parse_args()
    if a.command == "demo":
        from .demo import run
        sys.exit(0 if all(ok for _, ok in run(a.sector)) else 1)
    if a.command == "experiments":
        from .experiments import run_all
        print("390 jobs, about 4 to 10 minutes ...")
        run_all(); print("Saved results/results.json")
    from .charts import draw
    draw(); print("Charts saved in results/")


if __name__ == "__main__":
    main()
