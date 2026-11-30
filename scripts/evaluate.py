from pathlib import Path
import argparse
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wastewater_fgr.evaluation import tune, evaluate
from wastewater_fgr.forecasting import ROOT
parser = argparse.ArgumentParser()
parser.add_argument("--datasets", nargs="+", default=["cdc", "stanford"])
parser.add_argument("--use-frozen", action="store_true")
args = parser.parse_args()
if args.use_frozen:
    selected = json.loads((ROOT / "results" / "frozen_validation_selection.json").read_text())["selected"]
else:
    selected = tune(args.datasets)
evaluate(args.datasets, selected)
