from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from review.analysis import verify_and_export
from review.plots import build_all
p=argparse.ArgumentParser(description='Reproduce the existing research review; no optimization.')
p.add_argument('--replay',action='store_true',help='Also replay all frozen strategy signals from market data.')
args=p.parse_args()
verify_and_export()
print('PDF metrics reconciled.')
print(build_all().to_string(index=False))
if args.replay:
    from review.replay import replay_all
    print(replay_all().to_string(index=False))
