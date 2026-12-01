# BitHEL Bernoulli compression test

`BitHEL_Bernoulli_Fast_Test_v_0_1_1.py` generates binary sequences from a Bernoulli source at a chosen **target binary Shannon entropy**, compresses each sequence with BitHEL, decodes it, checks exact reconstruction, and reports aggregate compression statistics.

## Requirements

Install the dependency from the same directory:

```bash
python -m pip install -r requirements.txt
```

The package `bitarray` is required. The optional `psutil` package can help detect CPU affinity, but is not needed to run the test. The Python standard library supplies the other modules.

## Run with default parameters

```bash
python BitHEL_Bernoulli_Fast_Test_v_0_1_1.py
```

The defaults are **256 bits**, **target entropy 0.98 bits per source bit**, and **200 repetitions**, using a single worker.

## Change the test parameters

```bash
python BitHEL_Bernoulli_Fast_Test_v_0_1_1.py --length-com 512 --entropy 0.99 --repeats 1000
```

| Argument | Meaning | Default |
| --- | --- | --- |
| `--length-com N` | Number of source bits in each tested block. `N` must be positive. | `256` |
| `--entropy H` | Target binary Shannon entropy per bit. Range: `0.0` to `1.0`. | `0.98` |
| `--repeats R` | Number of tested Bernoulli blocks. `R` must be positive. | `200` |
| `--mode MODE` | CPU mode: `test_single_thread`, `custom`, `OS_friendly_max`, or `max_hardware`. | `test_single_thread` |
| `--threads T` | Number of **worker processes** requested when `--mode custom` is selected, subject to CPU limits. This option is not a request for Python threads. | `3` for `custom` |
| `--self-test` | Verify encoder bitstream equivalence, exact decoding, and suffix handling using deterministic reference cases instead of running the Bernoulli benchmark. | Off |

### Examples

```bash
# Source length 128 bits, target entropy 0.90, 500 blocks
python BitHEL_Bernoulli_Fast_Test_v_0_1_1.py --length-com 128 --entropy 0.90 --repeats 500

# Source length 512 bits, target entropy 0.99, 10,000 blocks
python BitHEL_Bernoulli_Fast_Test_v_0_1_1.py --length-com 512 --entropy 0.99 --repeats 10000

# Use four worker processes if sufficient CPU capacity is available
python BitHEL_Bernoulli_Fast_Test_v_0_1_1.py --mode custom --threads 4 --length-com 512 --entropy 0.99 --repeats 10000

# Verify encoding and decoding against independent reference mappings
python BitHEL_Bernoulli_Fast_Test_v_0_1_1.py --self-test
```

## What the program reports

| Output | Interpretation |
| --- | --- |
| `Avg input entropy` | Mean empirical Shannon entropy of the generated source blocks. |
| `Avg compressed entropy` | Mean empirical binary entropy of the *encoded bitstream*. It is not the compression ratio. |
| `Compression ratio` | Total original bits divided by total encoded bits, with the BitHEL header counted. Values above 1 indicate net compression. |
| `Compression saving (%)` | Signed percentage reduction of total encoded length relative to source length. Negative values mean expansion. |
| `Avg compression gain (bits)` | Mean signed bit savings per source block, including BitHEL framing. |
| `Avg compressed size (bits)` | Mean full encoded length per block. |
| `Total processed` | Number of blocks that passed exact reconstruction out of the requested repetitions. |
| `Successes (reduced bitlength)` | Blocks with positive **net** bit savings. |
| `Zero gain` | Blocks whose full encoded length equals the source length. |
| `Failures (increased bitlength)` | Blocks whose encoded length is greater than the source length. These are **not decompression errors**. |

`Elapsed time` and `Avg time` include random-sequence generation, any acceptance/rejection sampling, compression, decoding, validation, and Python printing. They **must not** be interpreted as separately measured BitHEL encoding or decoding latency or compared directly with paper timing tables.

## How Bernoulli blocks are generated

The program numerically inverts the binary entropy function to obtain the probability of a one-bit symbol, draws an independent Bernoulli bit sequence of the selected length, and computes that block's empirical entropy. Entropy is a **target**, not a guarantee of an exact finite-sample value.

For blocks shorter than 256 bits or targets below 0.10, the script retains only samples with empirical entropy within **0.03** of the target. This conditional sampling affects the distribution of retained blocks and should be disclosed when interpreting results. Some short-block targets are mathematically unattainable within that tolerance. The script now reports an explanatory error instead of sampling indefinitely. For target entropy zero, it constructs an explicitly all-zero block.

A block is never counted as a successful compression merely because a coded mode was selected. A successful result requires the **entire encoded frame** to be shorter than the source block. The two-bit raw marker may produce expansion. Every block is checked for exact reconstruction.

## Reproducibility

The fast test does not set a fixed random seed, so individual results vary between runs. It is a small interactive experiment rather than a replacement for the separate, fixed-input, large-sample manuscript evaluation. Record the command, source commit, dependency versions, and results when reporting a specific run.
