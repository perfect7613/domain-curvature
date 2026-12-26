---
language:
- en
tags:
- synthetic
- interpretability
configs:
- config_name: default
  data_files:
  - split: all_examples
    path: examples.jsonl
- config_name: text_pairs
  data_files:
  - split: train
    path: text_pairs/train.jsonl
  - split: test
    path: text_pairs/test.jsonl
- config_name: grouped
  data_files:
  - split: lookup
    path: grouped/lookup.jsonl
  - split: sum_train
    path: grouped/sum_train.jsonl
  - split: sum_test
    path: grouped/sum_test.jsonl
---
# Domain curvature task pairs

Deterministic synthetic benchmark for studying activation noise in a causal decoder. Generated with Python's random.Random(2027) by data.py. There are no real people or scraped examples. The split column determines use.

* lookup contains 2,000 distinct two-number keys, each associated with a random value from 0 to 96. Train and measure recall on these same associations.
* sum_train contains 8,468 ordered operand pairs. The target is (a+b) modulo 97.
* sum_test contains the remaining 941 ordered pairs for arithmetic generalization. A reversed pair may be in training.

Each eight-token prompt consists of relation (97 for lookup, 98 for addition), 99, two decimal digits of a, 100, two decimal digits of b, 101. The answer is a single vocabulary ID. Draw training batches with equal representation of lookup and sum_train. Never train on sum_test. This is a controlled next-token task with an explicit domain marker. It cannot establish specialization on natural language.

## Grouped split for the follow-up

In the original split, 849 of 941 test pairs have their reverse in training. For the grouped configuration, grouped.py draws 470 unordered off-diagonal pairs and one diagonal with seed 3407. It puts both orders of each selected pair in sum_test. The other addition rows form sum_train. The 2,000 lookup keys and answers stay fixed. A lookup and an addition can share operands, but they have different relation tokens.

Read the grouped configuration separately from the default pilot. The generator checks prompt uniqueness within each split, exact addition labels, vocabulary bounds, full pair coverage and disjoint unordered arithmetic keys. See grouped/audit.json for row counts and SHA-256 checksums. The experiment samples 896 of the 941 test rows per seed. Opposite orders are correlated. Treat the training seed as the replication unit.

## Text pairs

The text_pairs configuration renders grouped examples as prompt and completion strings for import. Domain names are metadata. Train has 10,468 rows and test has 941 sums. The experiments use the numeric version. See export_pairs.py for the exact rendering.
