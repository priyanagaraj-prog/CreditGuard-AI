"""CreditGuard AI command-line entry point.

  python run.py check                 verify environment + dataset
  python run.py eda                   exploratory analysis -> artifacts/ + reports/
  python run.py train [--quick]       train, tune, evaluate, save models
  python run.py all                   eda + train
  python run.py api                   start FastAPI on http://127.0.0.1:8000
  python run.py dashboard             start the Streamlit dashboard
  python run.py test                  run the test-suite
"""
import argparse
import importlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED = ["pandas", "numpy", "sklearn", "imblearn", "xgboost", "lightgbm", "shap",
            "fastapi", "pydantic", "uvicorn", "streamlit", "plotly", "seaborn",
            "matplotlib", "joblib", "pytest"]


def check_environment() -> int:
    print(f"Python {sys.version.split()[0]}")
    missing = []
    for name in REQUIRED:
        try:
            mod = importlib.import_module(name)
            print(f"  ok      {name:<12} {getattr(mod, '__version__', '')}")
        except ImportError:
            print(f"  MISSING {name}")
            missing.append(name)
    from src.data_loader import DatasetNotFoundError, DatasetValidationError, load_dataset
    print("\nDataset check:")
    try:
        _, report = load_dataset()
        print(report.summary())
    except (DatasetNotFoundError, DatasetValidationError) as err:
        print(err)
        return 1
    return 1 if missing else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CreditGuard AI")
    parser.add_argument("command", choices=["check", "eda", "train", "all", "api", "dashboard", "test"])
    parser.add_argument("--dataset", help="path to creditcard.csv (default: data/raw/creditcard.csv)")
    parser.add_argument("--quick", action="store_true", help="small/fast training run for smoke tests")
    parser.add_argument("--n-iter", type=int, default=None, help="hyper-parameter trials per model")
    parser.add_argument("--models", nargs="+", help="subset of models to train")
    parser.add_argument("--no-figures", action="store_true", help="skip PNG figure generation in EDA")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))

    if args.command == "check":
        return check_environment()

    if args.command in ("eda", "train", "all"):
        from src.data_loader import DatasetNotFoundError, DatasetValidationError
        try:
            if args.command in ("eda", "all"):
                from src.eda import run_eda
                run_eda(args.dataset, make_figures=not args.no_figures)
            if args.command in ("train", "all"):
                from src import config
                from src.train import run_training
                run_training(args.dataset, quick=args.quick, models=args.models,
                             n_iter=args.n_iter or config.DEFAULT_TUNING_ITERATIONS)
        except (DatasetNotFoundError, DatasetValidationError, ValueError) as err:
            print(f"\nERROR: {err}")
            return 1
        return 0

    if args.command == "api":
        import uvicorn
        uvicorn.run("api.main:app", host=args.host, port=args.port or 8000)
        return 0

    if args.command == "dashboard":
        cmd = [sys.executable, "-m", "streamlit", "run", str(ROOT / "dashboard" / "app.py")]
        if args.port:
            cmd += ["--server.port", str(args.port)]
        return subprocess.call(cmd)

    return subprocess.call([sys.executable, "-m", "pytest", "-q"], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
