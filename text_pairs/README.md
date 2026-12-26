# Prompt and completion export

Use train.jsonl for import as raw instruction examples. Map prompt to prompt and completion to completion. The domain column is metadata. Set aside test.jsonl, which contains 941 held-out sums. No rephrasing, reasoning traces or synthetic labels are needed. Each input already has a unique exact answer. The 10,468 training examples include 2,000 associations and 8,468 sums. The decoder experiment uses the equivalent numeric prompts from grouped.py and samples tasks equally. This text export has one copy of each row.
