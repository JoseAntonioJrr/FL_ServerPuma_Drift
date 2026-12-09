# QAD + QRPK Pilot Plan for ASTRA/PUMA

## Research question

Can a frozen snapshot of the round's global model recover the behavior of a
fake-quantized, structurally pruned client model under concept drift better
than label-only QAT and the existing ASTRA objective?

## What is compressed

1. **Structured pruning:** `--prune 1` activates the existing OPALA path from
   round 2 onward. Conv filters and linear neurons are physically removed in
   each selected client's transmitted/local model. The server retains the
   canonical full-size global structure so heterogeneous client updates can be
   aligned and aggregated.
2. **Transport quantization:** this reduces communication but is dequantized on
   receipt. It is disabled in the first pilot so the frozen QAD teacher is a
   genuine float global snapshot. Enable it later with `TRANSPORT_QUANT=1` as a
   separate ablation.
3. **Local fake quantization:** `--fake-quant-bits N` makes the student's local
   forward use N-bit dequantized weights while the optimizer updates float
   master weights. This is the quantization-aware component required by QAT/QAD.

These mechanisms must not be conflated in the paper or plots.

## Methods in the controlled pilot

All methods use the same CIFAR-10 ASTRA partition, client-selection seed,
label-swap drift, structured pruning, float transport, optimizer, local epochs,
and evaluation. Only the local objective/fake quantization changes.

| Method | Local forward | Objective |
|---|---|---|
| `baseline` | float master weights; PTQ only at evaluation | Existing ASTRA CE + proximal + curriculum KD |
| `qat` | fake-quantized | Label CE |
| `qad` | fake-quantized | KL(global round teacher || student), T=1 |
| `qad_hybrid` | fake-quantized | CE + KL + proximal |
| `qad_qrpk` | fake-quantized | Hybrid QAD plus normalized bin-distance gradient modulation |

The teacher is copied after loading/resizing the received global model, frozen,
and evaluated on each local batch with `no_grad`. It is fixed for that client's
entire local update in the round.

## Result audit (2026-12-09)

The first `qad_pilot_*_w8_prune1` batch is **not usable**. All five methods
collapsed to near-chance global accuracy while client-local accuracy stayed
between ~48% and 93%, which isolated the problem to server-side pruning and
aggregation rather than QAD. Three defects were found and fixed:

1. `_adjust_pruning_with_history` treated `training_time=None` as a number and
   raised `TypeError`, so a client that missed its first round stayed broken for
   every later round.
2. `prune_and_restructure` returns a **list of mask tensors**, but aggregation
   indexed it with parameter-name strings. The lookup silently failed and fell
   back to prefix slicing, moving retained filters into the wrong global
   channels. Aggregation now builds an explicit parameter-to-mask scatter.
3. Pruned positions were written back as zeros. Any filter pruned by every
   sampled client was erased permanently. Aggregation now keeps the current
   global value where a client has no support, and the classifier is no longer
   pruned. The FC input selection also used `.repeat()` (tiling the channel
   mask) instead of `.repeat_interleave()` (contiguous spatial blocks).

Keep the old folders only as bug evidence. The next run should be a short
`PRUNE=0` smoke to validate QAD on the clean aggregation path, followed by a
short `PRUNE=1` smoke that exercises the fixed scatter. Do not re-extract the
old folders.

## Run order


### 1. Environment and tests

The project requires Python 3.11 and `uv` (see `pyproject.toml`).

```bash
cd /path/to/FL_ServerPuma_Drift
uv sync
uv run python -m unittest discover -s tests -v
```

### 2. Small smoke tests

First run the two methods that isolate the objective without pruning. This is
the fastest gate: it checks QAD itself and avoids the pruning path entirely.

```bash
cd src/system
PRUNE=0 METHOD=baseline ROUNDS=4 DRIFT_ROUND=3 CLIENTS_PER_ROUND=2 MAX_CLIENTS=4 \
  EXP_NAME=qad_smoke_noprune_baseline ./run_qad_pilot.sh

PRUNE=0 METHOD=qad ROUNDS=4 DRIFT_ROUND=3 CLIENTS_PER_ROUND=2 MAX_CLIENTS=4 \
  EXP_NAME=qad_smoke_noprune_qad ./run_qad_pilot.sh
```

Only after those pass, run a short pruned smoke to exercise the fixed
mask/scatter path:

```bash
PRUNE=1 METHOD=baseline ROUNDS=4 DRIFT_ROUND=3 CLIENTS_PER_ROUND=2 MAX_CLIENTS=4 \
  EXP_NAME=qad_smoke_prune_baseline ./run_qad_pilot.sh

PRUNE=1 METHOD=qad ROUNDS=4 DRIFT_ROUND=3 CLIENTS_PER_ROUND=2 MAX_CLIENTS=4 \
  EXP_NAME=qad_smoke_prune_qad ./run_qad_pilot.sh
```

The launcher automatically limits the default drift-client range to the
configured `MAX_CLIENTS`. It can also be set explicitly, for example
`DRIFT_CLIENTS=0-3`.

Acceptance checks:

- both runs terminate and write a server HDF5 file;
- for `PRUNE=1`, the server log reports pruning from round 2 and client logs
  report fewer trainable parameters after pruning;
- for `PRUNE=0`, no pruning is reported and `G-orig`/`G-drift` climb above chance
  within the four rounds;
- QAD does not produce NaN/Inf losses;
- HDF5 attributes identify the objective and fake-quant bit-width;
- `G-orig`, `G-drift`, and `C-mix` all contain four points.

### 3. Pilot runs

Run at least three independent seeds. Keep method runs separate so a failed run
cannot overwrite another method.

```bash
for method in baseline qat qad qad_hybrid qad_qrpk; do
  METHOD="$method" SIMULATIONS=3 ROUNDS=20 DRIFT_ROUND=10 \
    EXP_NAME="qad_pilot_${method}_w8_prune1" ./run_qad_pilot.sh
done
```

Do not tune on the final test results. If hyperparameters need tuning, reserve a
validation seed or client subset and freeze the chosen configuration before the
three reported seeds.

## Primary and secondary outcomes

1. **Primary:** mean post-drift quantized `G-orig` across seeds
   (`rs_test_acc_orig_quant`). This measures retained original/global behavior
   at the target inference precision.
2. **Adaptation:** post-drift quantized `G-drift`, plus float `G-drift` and
   `C-mix` as diagnostics.
3. **Compression:** transmitted MB and pruned client parameter count.
4. **Stability:** standard deviation across seeds and failed/NaN runs.
5. **Trade-off:** `G-orig` retention versus `G-drift` adaptation. Pure QAD may
   preserve more but adapt less; hybrid QAD is expected to balance both.

## Decision gates

- If pure/hybrid QAD does not improve post-drift `G-orig` over QAT, do not claim
  behavior-preserving recovery; inspect teacher/student KL and quantization error.
- If `qad_qrpk` does not improve QAD or reduce quantization error, retain it as a
  negative ablation rather than part of the proposed method.
- If pruning dominates all differences, repeat a smaller diagnostic with
  `PRUNE=0`; this is an ablation, not the headline experiment.
- Only after the 8-bit pilot succeeds, test 4-bit and `fake_quant_layers=hidden`.
  Then test `TRANSPORT_QUANT=1` separately. With int8 transport, the teacher is
  a dequantized int8 snapshot rather than the pristine server model, so this is
  an intentionally different and harder setting.

## Known architectural caveat

Pruning physically shrinks each client model, but the server currently aligns
those heterogeneous updates into a canonical full-size global state for FedAvg.
Therefore, report **client/deployment model size** and **server global size** as
separate quantities. Do not claim that the canonical server model itself is
permanently structurally reduced without first changing the aggregation design.
