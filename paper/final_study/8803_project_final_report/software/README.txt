FROM FORECASTING TO RECONSTRUCTION
Lucheng Fu and Arnav Hiray · Georgia Institute of Technology

Unpack the archive and run the following commands from its top directory.
The DOC folder contains the course paper and slides. SRC contains the frozen
weekly correlation, a real Connecticut window, paired Tycho predictions,
and two Python programs. Python 3.10 or later is sufficient for the score
demo. For the reconstruction demo, install NumPy in a virtual environment:

  python -m venv .venv
  . .venv/bin/activate
  python -m pip install numpy
  python SRC/reconstruct.py
  python SRC/score.py

On Windows use .venv\Scripts\activate. The first demo combines cached
Chronos forecasts with visible residuals and checks its answers against the
archived estimates. It prints the hidden weeks' reports alongside its
estimates. score.py uses only the Python standard library and rebuilds the
main seven-method MAE/RMSE table from 15,928 matched target instances.
Both demos run offline after installation. No API keys or GPU are needed.

To use your own weekly series, install chronos-forecasting==1.5.3 and its
PyTorch dependencies. Obtain amazon/chronos-bolt-small (revision
772f3d25d38aec6d914c8949dab4462e2d46f5d8) from Hugging Face. Write a JSON
array of 26 weekly counts, with null for missing weeks, then run:
  python SRC/reconstruct.py --window window.json --model /path/to/checkpoint
The output is a JSON array of reconstructed counts with observations
preserved. The calibration is from US weekly measles reports; evaluate it
before applying it elsewhere. Source: Project Tycho Level 2 v1.1.0,
https://zenodo.org/records/12608994. Third-party weights are distributed
separately under their original terms.
