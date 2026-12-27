# 04 · ALFWorld

[Archived aggregate results](../../results/04_alfworld/summary.txt) · [Grouped bootstrap analysis](analyze_full.py)

![Success rates across seven policies](../../figures/alfworld_comparison.svg)

The study used a local base agent and a paid helper for advice. Each decision covers up to five environment steps within a 50-step limit. The supervisor can continue, request help up to twice or stop. Training used 300 games with matched-prefix branches. Evaluation used 134 valid_unseen games, 47 source groups and three seeds. The analysis averages seeds within game and resamples groups 10,000 times. Each displayed p-value is rounded.

BSO used 1.73 helper calls per episode and stopped in 35.1% of episodes. FQI used 1.77 calls and stopped in 27.6%. BSO minus FQI was −1.2 percentage points [−8.3, +5.8]. The periodic policy reached 48.3%. Stopping and timing differ across policies. The causal effect of removing STOP remains open.

## Replication boundaries

Only aggregate results and research code are distributed. ALFWorld data, model weights and episode logs are excluded. To reaggregate locally generated logs use `python analyze_full.py PATH_TO_RUN` here with train.jsonl, eval_test.jsonl and eval_calib.jsonl in that folder. The summary assumes three test seeds. The historical model identifiers, price estimates and client options in config.py and llm.py are provenance and may require updates.

For a pipeline check install the local requirements and separately provision ALFWorld games under ALFWORLD_DATA. Run from this folder with a fresh output directory.

```sh
mkdir -p ../../runs/alf-mock
python collect.py --mock --n_games 2 --out ../../runs/alf-mock/train.jsonl
python evaluate.py --mock --train ../../runs/alf-mock/train.jsonl --n_games 1 --out ../../runs/alf-mock/eval_test.jsonl
```

Mock runs use random agents. Live mode transmits task context to an external provider and can incur charges. It requires explicit BSO_ENABLE_PAID_HELPER=yes, a local Ollama model, provider credentials, BSO_SPEND_FILE and a positive finite BSO_MAX_USD. The ledger checks estimated historical cost before each call and cannot guarantee a billing ceiling. No default reproduction script runs this study.
