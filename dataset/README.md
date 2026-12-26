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
---
# Domain curvature task pairs

Deterministic synthetic benchmark for studying activation noise in a causal decoder. Generated with Python's random.Random(2027) by data.py. There are no real people or scraped examples. The split column determines use.

* lookup contains 2,000 distinct two-number keys, each associated with a random value from 0 to 96. Train and measure recall on these same associations.
* sum_train contains 8,468 ordered operand pairs. The target is (a+b) modulo 97.
* sum_test contains the remaining 941 ordered pairs for arithmetic generalization. A reversed pair may be in training.

Each eight-token prompt consists of relation (97 for lookup, 98 for addition), 99, two decimal digits of a, 100, two decimal digits of b, 101. The answer is a single vocabulary ID. Draw training batches with equal representation of lookup and sum_train. Never train on sum_test. This is a controlled next-token task with an explicit domain marker. It cannot establish specialization on natural language.
