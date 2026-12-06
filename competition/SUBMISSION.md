# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal
- Team lead: @irajmoradi
- Branch of the public fork that holds the final code: work

## What changed and why

Four changes in `halo/data/pipeline/` speed up the raw-text tokenize stage of `prepare_dataset.py`. The baked token
ids stay bit-identical.

1. Raw text is encoded a batch per tokenizer call (`build_text_batch_processor`). Before, each document had its own
   call. The batched Rust encode uses fewer CPU-seconds per token.
2. Under the fork start method, map workers read the map callable from memory by its cache key. Before, every worker
   unpickled the captured tokenizer before its first batch. A gigatoken proxy rebuilds its Rust backend in the child.
3. `tokenize_dataset` opts in to dealing its rows to the map workers round-robin, every 1024th row from each start
   (`coordinated_map(deal_rows=True)`). The 16 contiguous shards of the sample held 0.93x to 1.15x the mean text, so
   the longest shard set the map's wall time. The output reads back in input order through an indices mapping. A
   dealt map that writes a different number of rows raises, and one that asks for `with_indices` is refused.
4. The rejection filter judges integer-list rows in Arrow, in-process, in one pass from list offsets and each row's
   first mask value, through the split's indices mapping. Before, `datasets`' filter turned every token id into a
   Python object on 16 workers. Other column types keep the row predicate.

## Result

Text tokens per second over the row's pinned 100,000-document FineWeb-Edu sample, 16 map workers on 16 pinned CPUs:
3,442,092.8 at `base_commit` and 5,267,542.3 with the change, 1.530x, outside the noise margin of 25.0%. Both sides
ran in one Modal CPU container, 3 interleaved repeats each after a warm-up launch, and every check passed (inputs,
batch_digests, cold_launches, whole_launch). The row has no seed. This is the median of three runs of the final
commit in three fresh containers (1.449x, 1.530x, 1.564x), not the best of them.

- whole sample: 3,442,092.8 at the base, 5,267,542.3 with the change, in text-tokens/s

The same commit on `mistral-small-4-data-processing-cpu16` went from 3,452.9 to 5,224.1 rows/s (1.513x), again the
median of three containers (1.503x, 1.513x, 1.619x). The
tokenization rows of the other models, at commit `45b084ce` (same speed as the final commit within noise): gpt-oss-20b
1.520x, gemma4-26b-a4b 1.806x, nemotron-3.5-lightning 1.547x, inkling2-small 1.573x, qwen3-4b 1.759x.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

No GPU. Measured on Modal CPU containers (24 vCPU, 32 GB) in the competition image, with 16 CPUs pinned by the kit.
One launch took 47.0 to 48.5 s with the change and 59.8 to 69.7 s at `base_commit`. The full comparison,
`compare.py run mistral-small-4-tokenization-cpu16 --base <base_commit>`, took about 11 minutes.

## What it builds on

Nothing.

## Limits

- Batched encoding covers raw text (`mode: text`). Chat-mode tokenization keeps its per-row processor and gets the
  other three changes.
- Dealing is opt-in and used by `tokenize_dataset` only. A `DatasetDict`, a Json-typed input, a split of 1,024 rows or
  fewer and a single-process map are mapped undealt. The read-back index holds 8 bytes per row in memory.
- Under the spawn start method, workers still receive the pickled callable, once per map.
- Measured on Modal CPU containers only, not on the judges' node. A profile of the base put about 85% of a worker's
  time in the Rust encode itself, which none of these changes touches.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @irajmoradi, 2026-12-05
