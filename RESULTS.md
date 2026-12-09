# Mindral Ternary Stories | First experiments

8 December 2026

The wide transformer had the lowest development loss. Its packed checkpoint scores **1.348 bits per UTF-8 byte** on 1,224 held-out TinyStories. It uses **1,769,472 learned ternary weights**. These are internal results on a pinned subset.

| Model | Learned weights | Checkpoint bytes | Dev bits/byte | Held-out bits/byte | Correct endings / 24 | Both right / 12 pairs |
|---|---:|---:|---:|---:|---:|---:|
| Byte contexts | 2,000,000 | 400,005 | 1.863 | 1.883 | 12 | 0 |
| Word-aware contexts | 2,000,000 | 400,005 | 1.723 | 1.743 | 12 | 0 |
| Small Transformer | 851,968 | 170,398 | 1.441 | 1.456 | 12 | 0 |
| Wide Transformer | 1,769,472 | 353,899 | 1.336 | 1.348 | 12 | 0 |

Lower bits per byte means the model assigned higher probability to the observed story. The two Transformers share a separately stored 9,192-byte tokenizer. The context models require no tokenizer file.

## What changed the result

- Byte contexts minus word-aware contexts was **0.140 bits/byte** (95% paired story-bootstrap interval 0.136 to 0.144).
- Small Transformer minus wide transformer was **0.108 bits/byte** (95% paired story-bootstrap interval 0.106 to 0.109).
- Three sequential training passes raised development loss for both context models. The one-pass word-aware model scored 1.723 compared with 1.727 after three passes. That development decision fixed the epoch count for both context models.
- The neural runs used the same 2,218,665 target tokens in exactly the same sampled windows. Both ran 2,400 updates at seed 7. Their comparison isolates the size preset at this budget. The context models saw 32,976,433 training bytes in one sequential pass.

## What the models remember

The 12 paired tests change a single story fact and reverse the correct ending. Always choosing the more common ending can yield 12 correct individual answers and zero correct pairs. The table reports both. Each test compares the conditional log probability of the two full endings.

- Small Transformer got both versions right for none of the pairs.
- Wide Transformer got both versions right for none of the pairs.

## Reusing words from the current story

After the initial four-model comparison, we kept all wide-model weights fixed and mixed its predictions with a distribution over tokens previously seen in its current window. The development set selected a 5% mixture over options of 0%, 5%, 15% and 35%. The weights and mixture setting were fixed before the new evaluation.

On 2,582 additional stories (2,056,299 bytes), the original wide model scored **1.347 bits/byte**, and the memory version scored **1.334**. The paired improvement was **0.0129 bits/byte** (95% story-bootstrap interval 0.0120 to 0.0138). This second comparison uses the same new stories on both sides.

The cache gave 12/24 correct individual endings and 3/12 pairs with both correct. It followed both swaps on color, weather, temperature and missed both on door, cup, light. Overall individual accuracy stayed at 12/24. The freely generated samples still contain invented words and lose the opening premise.

Reproduce the memory version with `python src/neural.py sample --model runs/wide.mts --vocab runs/vocab.bft --cache 0.05 --seed 7`. The fixed 5% mixture and cosine multiplier are hyperparameters. The memory adds zero learned weights.

## Fixed-seed continuation

Prompt: `Lily found a key under the tree. She`. This is the first generation at seed 7 from the development winner, including the prompt. Sampling used the full output distribution apart from the reserved BOS and PAD tokens. The generation budget was 65 BPE tokens.

```text
Lily found a key under the tree. She liked to explore it because it was doctame! She wanted to play with her friends, and white cheered with them to dirt polo some, ride and dra each other. So whon the end, Lily helped the paper was move, and the morld
```

## Scope and replication

Training and evaluation used 37,099 distinct training stories, 1,277 development stories and 1,224 held-out stories with 1,007,200 scored text bytes. All came from checksum-pinned prefixes of the original TinyStories train and validation files. Development and evaluation retain separate, exact-deduplicated stories. The official competition scoring protocol was unavailable for this run. The study used one neural seed and one corpus slice. The paired intervals capture evaluation-story sampling variability only.

Blackforge supplied the byte BPE and BlackBit ternary codec. The neural models used PyTorch for CPU training and inference. All model parameters, including embeddings, output layers and zero slots, are counted, with float shadows and optimizer states used only during training. The wider model plus the tokenizer totals 363,091 bytes including headers. Treating each field of the 765 merge triples as an extra parameter still leaves the wider model below two million.

Read README.md in the experiment bundle for build, training and evaluation commands. Raw per-story losses, probe margins, training logs, SHA-256 hashes and the packed checkpoints are included. The next discriminating experiment is a longer context window at a matched token budget, evaluated on stories with a fact introduced early and used late.

Sources: [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64) · [Blackforge revision](https://github.com/federicobarrosgiuffrida/blackforge-private/tree/12c7ba917554438e81bb305cccfe3d1aef223d32).
