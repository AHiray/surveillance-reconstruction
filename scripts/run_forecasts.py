from pathlib import Path
import argparse
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wastewater_fgr.forecasting import generate

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", choices=["cdc", "stanford"], default="cdc")
parser.add_argument("--lag", type=int, default=0)
parser.add_argument("--site-limit", type=int)
parser.add_argument("--scenarios", nargs="+")
parser.add_argument("--seed-limit", type=int, default=3)
args = parser.parse_args()
generate(args.dataset, args.lag, args.site_limit, args.scenarios, args.seed_limit)
