# Published unseen-sensor methods, plug-ins for `others/bench_unseen.py --model ext:<name>`

Each `<name>.py` defines `class Model(nn.Module)` and optionally a dict `TRAIN = dict(lr, wd, bs, epochs, patience, clip)`
(defaults lr 1e-3, wd 0, bs 64, epochs 100, patience 20, clip None).

`Model(ctx)`, ctx keys:
- `N`, `C`: sensors, channels. Channel 0 = flow standardised with (`mean`, `std`); channel C-2 = time of day in [0, 1);
  channel C-1 = day of week / 7.
- `A` (N, N) numpy 0/1 road adjacency (directed edge list); `es`, `ed`, `ec`: edge source, target, road distance.
- `hold` numpy bool (N,): unseen sensors (absent in training). Known = ~hold.
- `data` torch (T, N, C) standardised series on GPU; `flow` torch (T, N) raw flow (0 = missing); `t_end`: first index
  after the training period; `idx_train`: training forecast origins; `dev`; `seed`.

`forward(x)`: x (B, 12, N, C) = the 12 input steps (origin at the last step); returns (B, 12, N) standardised forecast
of the next 12 steps for every sensor. A sensor that does not exist yet ("dead") has raw flow 0 in its inputs, i.e.
x[..., 0] = -mean/std. During training the unseen sensors are always dead and excluded from the loss (loss = masked
MAE on known sensors, raw units). At test the unseen sensors' live inputs are given (also a 'krig' run with them dead).

Optional hooks:
- `train_mask(live)` -> (N,) float mask of sensors whose inputs are visible this training step (live = 1 for known,
  0 for unseen). Use it for the method's own node masking / virtual-node scheme. Masked sensors are still in the loss
  if they are known.
- `extra_loss()` -> scalar added to the loss (e.g. a contrastive or regularisation term computed in the last forward).
- `set_unseen_days(k)`, k in '0', '1', '3', '7', 'full': if the method uses a new sensor's own history, rebuild any
  per-sensor features for the unseen sensors from data[t_end - k*288 : t_end] only ('0' = none, 'full' = whole
  training span). Known sensors always use the whole training span [0, t_end). Called after training, before each
  test. Never read data at or after t_end for any sensor-level feature.
Rules: no learnable per-sensor parameters (methods must be inductive); no access to test-period targets.

Transductive plug-ins (methods that fit per-sensor parameters for a new sensor on its own k days):
- `NODE_PARAMS = ['attr', ...]`: module-level list of the model's (N, ...) parameters that hold one row per sensor.
  These are the only per-sensor learnable parameters allowed. After training, for each k the unseen sensors' rows are
  reset to the mean of the known rows (k = 0 stops here), then fitted with everything else frozen on the unseen
  sensors' windows inside their last k days of the training span (Adam lr 1e-2, `--fit_steps` steps, batch 32, early
  stopping on the last 20 % of those windows). Do not also define `set_unseen_days`.
- optional `fit_loss(hc)` -> scalar added to the fitting loss (the method's own regulariser on the new rows; hc =
  indices of the unseen sensors).
