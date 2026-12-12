# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): gemma4-26b-a4b-data-processing-cpu16
- Best-use tracks: modal
- Team lead: @irajmoradi
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

Twelve changes in `halo/data/pipeline/` and the prepare tool speed up the packed raw-text bake of `prepare_dataset.py`. The baked rows stay
bit-identical, both `input_ids` and `seq_lengths`.

1. Raw text is encoded a batch per tokenizer call (`build_text_batch_processor`). Before, each document had its own
   call. The batched Rust encode uses fewer CPU-seconds per token.
2. The batch processor returns an Arrow table of int32 ids and an int8 mask, the types `datasets` stores. Before, it
   built a Python list per row, which `datasets` then scanned and converted back to Arrow. A stock fast tokenizer is
   called through its backend's `encode_batch`, at most 8 Mi characters per call, and each encoding's ids go
   straight into one int32 buffer, so a batch never holds a Python int per token at once. A batch holding an id past
   int32 is returned as int64 lists, and any other tokenizer is called once per document, as at the base.
3. Under the fork start method, map workers read the map callable from memory by its cache key. Before, every worker
   unpickled the captured tokenizer before its first batch. A gigatoken proxy rebuilds its Rust backend in the child.
4. `tokenize_dataset` opts in to dealing its rows to the map workers round-robin, every 1024th row from each start
   (`coordinated_map(deal_rows=True)`). The 16 contiguous shards of the sample held 0.93x to 1.15x the mean text, so
   the longest shard set the map's wall time. The output reads back in input order through an indices mapping with a
   closed-form inverse. A dealt map that writes a different number of rows raises, and one that asks for
   `with_indices` is refused.
5. The rejection filter judges integer-list rows in Arrow, in-process, in one pass from list offsets and each row's
   first mask value, through the split's indices mapping. Before, `datasets`' filter turned every token id into a
   Python object on 16 workers. Other column types keep the row predicate.
6. `bfd` and `bfd_split` packing run in-process (`halo/data/pipeline/bfd_packing.py`). Before, a 16-worker pool
   packed the split, and starting and joining it cost three times the packing. Bins come from row lengths alone: a
   bisect over the distinct free spaces picks exactly the bin TRL's segment tree picks, batch by batch as TRL's map
   packs. The packed rows are sliced from their own chunks and written in groups of about 2^26 tokens, so memory
   stays bounded and no offset overflows.
7. A bake whose packer truncates (`bfd`) encodes each document only up to the first line start past `max_length`
   tokens (`halo/data/pipeline/line_prefix.py`). On the sample, 12.85% of the tokens the base encoded were past that
   cut and were dropped. The document is encoded in pieces that end where a line starts after a newline and opens
   with neither whitespace nor `/`. Byte-level BPE regex splits such as Mistral's always split there, so the pieces'
   ids are an exact prefix of the whole document's. A gate checks that split on the tokenizer's own pre-tokenizer
   over a grid of line ends and openers, and refuses split regexes that read behind a match, BPE dropout and added
   tokens that strip whitespace or hold a newline. It also accepts a SentencePiece-style BPE such as Gemma 4's that
   splits only at newline-free literals, merges nothing onto a newline and does not ignore merges. The tokenize
   stage on its own, which the tokenization row measures, still encodes whole documents.
8. A dealt map under the fork start method maps its shards in a fork tree: each process forks half the shards it
   holds to a child, then maps its own, and writes exactly the shard file `datasets`' multi-worker map writes. That
   map then loads the files, so its pool's serial forks, its Manager and its wait for worker teardown leave the
   critical path. Tree processes behave like the pool's workers, and a failing shard raises its own exception.
   The tree runs only while SIGCHLD has its default action.
9. The map cache key hashes the tokenizer backend's serialized state without a JSON round trip of all of it.
10. The prepare tool freezes its import-time objects out of the garbage collector, so no full collection in the
    bake or its forked workers rescans them.
11. Under the same conditions the prepare tool loads the input dataset in a forked process while it loads the
    tokenizer. The process sends the prepared dataset back as the paths of its cache files, with its log records for
    the tool to log; a failed load prints its traceback there and raises in the tool.
12. A tokenizer of Gemma 4's form encodes each document as pieces (`halo/data/pipeline/barrier_pieces.py`). The form
    is a byte-fallback BPE whose normalizer only writes the space mark for each space, with no split. Cuts fall
    between two characters that no vocabulary token holds side by side. Every merge's result is a vocabulary token,
    so no merge crosses a cut, and the pieces' ids concatenate to the whole document's. Each worker encodes each
    distinct piece once with the tokenizer's own backend and builds every document's ids from that memo with one
    numpy gather. On the sample, 94.6 million pieces hold 1.19 million distinct ones. A text holding an added token's
    text encodes whole. The gate refuses dropout, `ignore_merges`, byte tokens that merge, added tokens that hold
    whitespace or are normalized, and any other normalizer or pre-tokenizer.

## Result

Rows per second over the row's pinned 100,000-document FineWeb-Edu sample, 16 map workers on 16 pinned CPUs: 2,516.7
at `base_commit` and 15,276.5 with the change, 6.070x, on Gemma 4 26B A4B. Both sides ran in one Modal CPU container, 3
interleaved repeats each after a warm-up launch, and every check passed (inputs, batch_digests, cold_launches,
whole_launch). The row has no seed. The result is the median of five runs of the submitted code in five fresh
containers (5.848x, 6.008x, 6.070x, 6.099x, 6.326x), not the best of them.

- whole sample: 2,516.7 at the base, 15,276.5 with the change, in rows/s

Change 12 alone, against the code before it (the previous entry, 2.505x over five containers) in the same container,
ran 1.987x and 2.248x, and its first version ran 2.128x, 2.346x, 2.355x and 2.299x.

Gemma 4's tokenizer takes the SentencePiece-style route of the line-prefix gate (change 7), which alone ran 1.107x,
1.113x and 1.002x against the previous final in the same container. The change is in shared code, and this is its only
entry, in the track where it gained most. Change 12's gate refuses the other models' tokenizers, which keep changes 1
to 11 (Mistral Small 4 ran 1.000x against the code before change 12). On their data-processing rows changes 1 to 11
ran, each the median of five containers: Nemotron 3.5 Lightning 2.327x, Inkling 2 Small 2.272x, gpt-oss-20b 2.253x, Muse Glimmer 30B
2.252x, Mistral Small 4 2.160x (1.751x on its tokenization row) and Qwen3 4B 2.002x. Their runs are under
`competition/artifacts/final-median` and `competition/artifacts/other-models`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

No GPU. Measured on Modal CPU containers (24 vCPU, 32 GB) in the competition image, with 16 CPUs pinned by the kit.
The median launch took 34.6 s with the change and 66.6 s at `base_commit`. The full comparison is
`compare.py run gemma4-26b-a4b-data-processing-cpu16 --base <base_commit>`.

## What it builds on

Nothing.

## Limits

- Batched encoding covers raw text (`mode: text`). Chat-mode tokenization keeps its per-row processor and gets the
  other changes.
- Dealing is opt-in and used by `tokenize_dataset` only. A `DatasetDict`, a Json-typed input, a split of 1,024 rows or
  fewer and a single-process map are mapped undealt. The read-back index holds 8 bytes per row in memory.
- In-process packing covers `bfd` and `bfd_split`; `wrapped` packing keeps its worker pool.
- Line-prefix encoding needs a byte-level BPE or a SentencePiece-style BPE that passes the gate, on a tokenizer that
  overrides nothing on the fast call's path; other tokenizers, gigatoken's among them, encode whole documents as before.
- Under the spawn start method, workers still receive the pickled callable, once per map.
- The fork tree and the overlapped input load run only under the fork start method with SIGCHLD at its default
  action, the tree only for a dealt map with no shard set of that map cached; otherwise the bake runs as before.
- A worker of the fork tree that exits, is killed or raises `SystemExit` or `KeyboardInterrupt` surfaces as that
  exception or as a `RuntimeError` naming the exit code or signal, where the base's pool raised its own "abruptly
  died" `RuntimeError`. Exceptions a worker raises come back with the same type and message.
- The overlapped load runs `load_input_dataset` in the loading process: a mock patched over it records its calls
  there, not in the tool, and a warning it raises is not issued again. Its log records are.
- The direct `encode_batch` call covers a stock fast tokenizer whose backend neither truncates, pads nor splits
  special tokens differently; gigatoken and custom tokenizers are called once per document, as at the base.
- `bfd_split` at `max_length` 1 peaks higher in memory than the base (2.1 GB against 1.5 GB on 10,000 rows), though
  bounded per batch.
- Barrier pieces need a tokenizer of Gemma 4's form that passes the gate. Gemma 3, whose added tokens hold newlines and
  runs of the space mark, is refused and encodes as before. A worker remembers at most 2^20 distinct pieces (about
  128 MB) and then starts its memo over.
- Measured on Modal CPU containers only, not on the judges' node. A profile of the base put about 85% of a map
  worker's time in the Rust encode itself. Change 12 gives it less text to encode; changes 1 to 11 leave it as it is.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @irajmoradi, 2026-12-05
