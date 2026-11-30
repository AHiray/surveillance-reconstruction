"""Small synthetic demonstration. Not evidence for the paper's findings."""
import argparse
import numpy as np
from wastewater_fgr.core import reconstruction, forecast_local_level_kalman
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--chronos',action='store_true',help='Use separately downloaded pinned local model')
args=parser.parse_args()
days=np.arange(0,113,7)
values=4+0.3*np.sin(days/25)
histories=np.stack([reconstruction(112,days,values,k,context_length=56) for k in ['locf','linear','smooth','local_trend','missing']])
level=forecast_local_level_kalman(112,days,values,14,q_over_r=.01)
print(f'Synthetic example: {len(days)} weekly measurements; histories shape {histories.shape}.')
print(f'Kalman 14-day point forecast: {level[0]:.3f} log units (flat).')
if args.chronos:
 from wastewater_fgr.forecasting import ChronosForecaster
 predictions=ChronosForecaster().predict(histories)
 print(f'Local Chronos forecast shape: {predictions.shape}; no training performed.')
 print(f'Equal-four first-day prediction: {predictions[:4,0].mean():.3f}; raw Chronos: {predictions[4,0]:.3f}')
else:
 print('No model, measurements, or network needed. Add --chronos only after acquiring the model.')
