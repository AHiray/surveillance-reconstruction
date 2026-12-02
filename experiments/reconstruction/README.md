# Reproducing the masked reconstruction experiment

Start in the repository root. Use an empty output path. The main runner refuses to replace an existing directory. The companion scripts write their own results inside the directory passed to them. The archived run is in `experiments/reconstruction/results`. [Research report](REPORT.md)

## Environment and weights

The recorded run used Python 3.12, an A100, torch 2.7.1, transformers 4.54.0, chronos-forecasting 1.5.3, huggingface-hub 0.34.1, numpy 1.26.4, pandas 2.2.2, scipy 1.13.1, scikit-learn 1.4.2 and matplotlib 3.8.4. The project environment already contains the pinned Bolt weights. Extend an isolated environment with the extra inference packages. The historical MOMENT package specifies different dependency pins, so install its wheel without replacing the tested project stack. This host used the existing Chronos runtime in /tmp/fgr-runtime and the extra wheels in /tmp/recon-fm/lib. On another host with those packages on the Python path, only src is needed in PYTHONPATH.

```bash
python -m pip install --no-deps momentfm==0.1.4 tabpfn==2.2.1
python -m pip install 'tabpfn-common-utils==0.2.8' eval-type-backport pydantic-settings 'posthog~=6.7' backoff distro
export PYTHONPATH="src:/tmp/fgr-runtime:/tmp/recon-fm/lib"
export MOMENT_PATH=/tmp/recon-fm/moment
export TABPFN_PATH=/tmp/recon-fm/tabpfn-v2-regressor.ckpt
mkdir -p "$MOMENT_PATH"
for file in config.json model.safetensors; do
  curl -fLsS "https://huggingface.co/AutonLab/MOMENT-1-small/resolve/411e288267f82cce86296dbe4d6c8bc533cc162f/$file" -o "$MOMENT_PATH/$file"
done
curl -fLsS https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/main/tabpfn-v2-regressor.ckpt -o "$TABPFN_PATH"
sha256sum "$MOMENT_PATH/model.safetensors" "$TABPFN_PATH" models/chronos-bolt-small/model.safetensors
```

Expected weight hashes, in that order, are `785e6c6f57ffa7cac7e2a1fff6369618d49f2f441563ddea76c866231e5aa877`, `2ab5a07d5c41dfe6db9aa7ae106fc6de898326c2765be66505a07e2868c10736` and `06a6a19bbe74bc10a9cd193bd4bf2bf638ae07f7e0d51653ae7ab8ea968a21dd`. Use the project Tycho Level 2 v1.1.0 CSV and archived CDC report snapshot. The per-domain design JSON records data-content hashes, held series and fitted output weights. [Data documentation](../../docs/DATA.md)

## Commands

```bash
export TABPFN_DISABLE_TELEMETRY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
exp=experiments/reconstruction
out=/tmp/reconstruction-replication
python "$exp/run.py" --smoke --output "${out}-smoke"
python "$exp/run.py" --output "$out"
RECON_TRAIN_SEED=37 python "$exp/tune.py" "$out" tycho cdc
RECON_TRAIN_SEED=89 python "$exp/tune.py" "$out" tycho cdc
python "$exp/tabular.py" "$out" tycho cdc
python "$exp/verify.py" "$out"
python "$exp/score.py" "$out"
```

The initial smoke run contained 600 Tycho and 88 CDC hidden report instances. The full source audit passed on all 12,624 and 18,448 train/validation/test instances respectively. The tuning script also checks that the zero-initialized adapter reproduces the frozen model before its first update. Set CUDA_VISIBLE_DEVICES to select a free GPU. LoRA and TabPFN entry points require CUDA in this implementation.

## Results files

- `*_points.csv.gz` contains the masked-window id, original series, split, series holdout flag, calendar start date, intended hiding rate, condition, seed, zero-based grid offset, hidden truth, count of original exact reports and paired predictions. Add the offset in weeks for Tycho or days for CDC. Within a domain use (window, t) as the join key.
- `*_inputs.npz` stores the actual model inputs indexed by window. NaN denotes unavailable. Comparing with the points file separates original absences from artificial targets. All point-based errors are computed after nonnegative clipping.
- `*_lora*.csv.gz` contains paired low-rank-tuned predictions. The unsuffixed file uses seed 37. Corresponding JSON contains epoch selection and validation scores, and local PT files contain the learned low-rank matrices. Re-running tune.py regenerates the weights.
- `*_tabular_subset.csv.gz` contains predictions of TabPFN and the full-run frozen and output-adapter baselines on precisely its scored subset.
- `metrics.csv` contains all-condition and condition-by-rate metrics. The sentinel `rate=0` in rows labelled `all` means aggregated rates. `tiles` counts unique original windows, `windows` counts mask instances, and `points` counts artificial targets. `n_peaks` is the timing denominator, `n_trends` counts nonflat target changes. `paired.csv` uses first method minus second, and `gap_lengths.csv` reports site-macro MAE by realized calendar gap position/length.
