"""BitHEL encoder, decoder, and configurable Bernoulli block benchmark.

The 12 fixed prefix-code modes retain their published bitstream format.
Use --length-com, --entropy, and --repeats to configure the experiment.

Install dependencies using: python -m pip install -r requirements.txt
"""

from bitarray import bitarray, decodetree
from bitarray.util import ba2int, int2ba
from collections import Counter
from datetime import datetime
import argparse
import math
import platform
import subprocess
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
from itertools import islice, permutations
import math
import random
import os


# === Hardware compression modes ===
# Set this here or override at runtime with --mode / --threads.
# Modes: custom, test_single_thread, OS_friendly_max, max_hardware
HARDWARE_COMPRESSION_MODE = "test_single_thread"
CUSTOM_THREADS = 3
OS_FRIENDLY_RESERVED_FRACTION = 0.20  # Reserve at least one logical CPU.
# Avoid process startup and inter-process transfers for very small files.
PARALLEL_MIN_BYTES = 512 * 1024
# Worker tasks are framed chunks. Large enough to amortize inter-process costs.
PARALLEL_TASK_TARGET_BYTES = 256 * 1024
CPU_MODES = ("custom", "test_single_thread", "OS_friendly_max", "max_hardware")

# === Compression Maps ===
# The fixed-length, four-bit alphabet is a complete prefix code.
_NIBBLE_CODES = {i: bitarray(f"{i:04b}", endian="big") for i in range(16)}
_NIBBLE_TREE = decodetree(_NIBBLE_CODES)
_RAW_HEADER = bitarray('11', endian='big')


def generate_maps():
    """Build immutable mode data once, instead of building strings per frame."""
    p_codes = ('010', '011')
    z_codes = ('1001', '1000', '0000', '0001', '0010', '0011',
               '1100', '1101', '1110', '1111')
    n_codes = ('10100', '10101', '10110', '10111')
    code_bits = tuple(bitarray(x, endian='big')
                      for x in p_codes + z_codes + n_codes)

    mode_codes = []
    mode_trees = []
    mode_gains = []
    mode_code_lengths = []
    mode_headers = []

    # Exactly the same 12 permutations and mode order as the original code.
    for a, b, c, d in list(permutations(range(4)))[::2]:
        p = ((a << 2) | a, (a << 2) | b)
        z = ((a << 2) | c, (a << 2) | d,
             (b << 2) | a, (b << 2) | b,
             (b << 2) | c, (b << 2) | d,
             (c << 2) | a, (c << 2) | b,
             (d << 2) | a, (d << 2) | b)
        n = ((c << 2) | c, (c << 2) | d,
             (d << 2) | c, (d << 2) | d)

        symbols = p + z + n
        codebook = dict(zip(symbols, code_bits))
        # Each mode covers all 16 possible nibbles exactly once.
        assert len(codebook) == 16
        mode_codes.append(codebook)
        mode_trees.append(decodetree(codebook))
        mode_gains.append(p + n)  # 2 gains of +1 and 4 gains of -1
        mode_code_lengths.append(tuple(len(codebook[i]) for i in range(16)))
        mode_headers.append(_NIBBLE_CODES[len(mode_headers)])

    return (tuple(mode_codes), tuple(mode_trees), tuple(mode_gains),
            tuple(mode_code_lengths), tuple(mode_headers))


(_MODE_CODES, _MODE_TREES, _MODE_GAINS,
 _MODE_CODE_LENGTHS, _MODE_HEADERS) = generate_maps()


# === Compression ===
def compress_bits_ba(bits_in: bitarray, value_len: int = 8192) -> bitarray:
    """Pick the best of 12 modes with one histogram; encode only ONCE."""
    frame = bits_in[:value_len]
    full_bits = len(frame) & ~3

    # Decode each 4-bit input symbol to a 0..15 index using C-level bitarray.
    symbols = list(frame[:full_bits].decode(_NIBBLE_TREE))
    frequencies = [0] * 16
    for symbol, count in Counter(symbols).items():
        frequencies[symbol] = count

    # 3-bit symbols save 1 bit, 5-bit symbols cost 1 bit.
    # The raw 2-bit header beats the compressed 4-bit header unless gain > 2.
    best_mode = 12
    best_gain = 2
    for mode, (p0, p1, n0, n1, n2, n3) in enumerate(_MODE_GAINS):
        gain = (frequencies[p0] + frequencies[p1]
                - frequencies[n0] - frequencies[n1]
                - frequencies[n2] - frequencies[n3])
        if gain > best_gain:  # First mode wins ties, as in original code.
            best_mode = mode
            best_gain = gain

    if best_mode == 12:
        result = _RAW_HEADER.copy()
        result.extend(frame)
        return result

    result = _MODE_HEADERS[best_mode].copy()
    result.encode(_MODE_CODES[best_mode], symbols)
    if full_bits != len(frame):
        result.extend(frame[full_bits:])  # Preserve any 1..3 trailing bits.
    return result


# === Decompression ===
def decompress_bits_ba(bits_in: bitarray, data_len: int = 8192) -> tuple[bitarray, bitarray]:
    """Decode the known number of 4-bit symbols once, leaving frame padding.

    The original decoder repeatedly tried candidate lengths, decoding the
    same data many times.  The output length tells us exactly how many
    4-bit input symbols were encoded, so no length search is necessary.
    """
    if bits_in[:2] == _RAW_HEADER:
        return bits_in[2:2 + data_len], bits_in[2 + data_len:]

    if len(bits_in) < 4:
        raise ValueError("Incomplete compressed frame header")
    mode = ba2int(bits_in[:4])
    if mode >= len(_MODE_TREES):
        raise ValueError(f"Invalid compression mode: {mode}")

    complete_symbols, trailing_bits = divmod(data_len, 4)
    encoded = bits_in[4:]
    iterator = encoded.decode(_MODE_TREES[mode])
    symbols = list(islice(iterator, complete_symbols))
    if len(symbols) != complete_symbols:
        raise ValueError("Truncated compressed frame")

    # bitarray >= 3.9 exposes the consumed bit offset directly.
    consumed = getattr(iterator, 'index', None)
    if not isinstance(consumed, int):
        # Compatible with earlier bitarray versions too.
        lengths = _MODE_CODE_LENGTHS[mode]
        consumed = sum(lengths[symbol] for symbol in symbols)

    result = bitarray(endian='big')
    result.encode(_NIBBLE_CODES, symbols)
    if trailing_bits:
        tail_end = consumed + trailing_bits
        if tail_end > len(encoded):
            raise ValueError("Truncated compressed frame tail")
        result.extend(encoded[consumed:tail_end])
        consumed = tail_end
    return result, bits_in[4 + consumed:]


# === Supporting Functions ===
def shannon_entropy(bits: bitarray) -> float:
    if not bits:
        return 0.0
    # The bitarray.count() operation runs in C and replaces Counter(bits).
    return binary_entropy(bits.count(1) / len(bits))


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -p * math.log2(p) - (1 - p) * math.log2(1 - p)


@lru_cache(maxsize=256)
def p_from_entropy(target_entropy: float) -> float:
    """Invert the monotonic half of H_b(p) and cache the result."""
    if target_entropy <= 0.0:
        return 0.0
    if target_entropy >= 1.0:
        return 0.5

    low, high = 0.0, 0.5
    for _ in range(45):
        mid = (low + high) / 2
        if binary_entropy(mid) < target_entropy:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def generate_bernoulli_bitarray(length: int, target_entropy: float) -> bitarray:
    p = p_from_entropy(target_entropy)
    if p == 0.0:
        # bitarray(length) allocates bits without initializing their values.
        zero_bits = bitarray(length, endian='big')
        zero_bits.setall(0)
        return zero_bits
    if p == 0.5:
        return int2ba(random.getrandbits(length), length=length, endian='big')
    return bitarray(random.choices((0, 1), cum_weights=(1.0 - p, 1.0),
                                   k=length), endian='big')


def available_logical_cpus():
    """Respect CPU affinity/cgroup limits when the OS makes them available."""
    total = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            total = min(total, len(os.sched_getaffinity(0)))
        except (OSError, NotImplementedError):
            pass
    # On Windows, processor affinity can also constrain the process.
    try:
        import psutil  # Optional; not required to run the codec.
        affinity = psutil.Process().cpu_affinity()
        if affinity:
            total = min(total, len(affinity))
    except (ImportError, AttributeError, OSError, ValueError):
        pass
    # Container CPU quotas may be smaller than the visible affinity set.
    if sys.platform.startswith("linux"):
        try:
            with open("/sys/fs/cgroup/cpu.max", encoding="ascii") as cg:
                quota, period = cg.read().split()[:2]
            if quota != "max":
                total = min(total, max(1, int(quota) // int(period)))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return max(1, total)


def processor_name():
    name = platform.processor().strip()
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as cpuinfo:
                for line in cpuinfo:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        except OSError:
            pass
    elif sys.platform == "darwin":
        try:
            return subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                text=True, timeout=2).strip() or name
        except (OSError, subprocess.SubprocessError):
            pass
    elif os.name == "nt":
        return os.environ.get("PROCESSOR_IDENTIFIER", name) or "Unknown processor"
    return name or platform.machine() or "Unknown processor"


def select_worker_count(mode, custom_threads):
    if mode not in CPU_MODES:
        raise ValueError(f"Unknown hardware mode: {mode}")
    available = available_logical_cpus()
    if mode == "test_single_thread":
        # The codec itself uses one worker; also constrain common numerical libs.
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            os.environ[key] = "1"
        workers = 1
    elif mode == "custom":
        if custom_threads < 1:
            raise ValueError("CUSTOM_THREADS / --threads must be >= 1")
        workers = min(custom_threads, available)
    elif mode == "max_hardware":
        workers = available
    else:  # OS_friendly_max: leave ~20% of logical CPUs for the OS.
        reserve = max(1, math.ceil(available * OS_FRIENDLY_RESERVED_FRACTION))
        workers = max(1, available - reserve)
    # Python's ProcessPoolExecutor on Windows supports at most 61 workers.
    if os.name == "nt":
        workers = min(workers, 61)
    return workers, available


def print_hardware_mode(mode, workers, available):
    print(f"Hardware compression mode: {mode}")
    print(f"Processor name: {processor_name()} Using threads {workers} of possible {available} threads")


def ordered_parallel_results(pool, task_fn, tasks, max_in_flight):
    """Yield work in input order without queuing an entire file in RAM."""
    iterator = iter(tasks)
    inflight = deque()

    def submit_next():
        try:
            payload, n_frames = next(iterator)
        except StopIteration:
            return False
        inflight.append((pool.submit(task_fn, payload), n_frames))
        return True

    for _ in range(max_in_flight):
        if not submit_next():
            break
    while inflight:
        future, n_frames = inflight.popleft()
        yield future.result(), n_frames
        submit_next()

# === Benchmark Runner ===
def _benchmark_case(job):
    i, length_com, entropy_lvl = job
    # The source filter used for short blocks must not run indefinitely.
    for _attempt in range(100_000):
        ct = generate_bernoulli_bitarray(length_com, entropy_lvl)
        se = shannon_entropy(ct)
        if entropy_lvl < 0.1 or length_com < 256:
            if abs(se - entropy_lvl) <= 0.03:
                break
        else:
            break
    else:
        raise RuntimeError(
            f"Could not sample length={length_com}, target entropy={entropy_lvl} "
            "within tolerance 0.03 after 100,000 attempts."
        )
    c1 = compress_bits_ba(ct, length_com)
    test = c1.copy()
    messages = []
    if len(c1) < length_com:
        test += int2ba(random.getrandbits(length_com - len(c1)),
                       length=length_com - len(c1), endian='big')
        messages.append(f"[ {i} ] Number of bits padded to the full analyzed length: {length_com - len(c1)}")
    elif len(c1) > length_com:
        messages.append(f"[ {i} ] Number of bits increased by: {len(c1) - length_com}")
    else:
        messages.append(f"[ {i} ] The number of bits remained unchanged")

    d1, d2 = decompress_bits_ba(test, length_com)
    same_string = ct == d1
    if not same_string:
        messages.append("\nCompression failure: the string after decompression differs from the string before compression!!!")
        messages.append("Before compression " + str(ct))
        messages.append("After compression: " + str(c1))
        messages.append("After compression (including additional bits to complete the frame): " + str(test))
        messages.append("After decompression: " + str(d1))
        messages.append("After decompression (additional bits from the frame): " + str(d2))
        fit = len(test) <= len(ct)
        messages.append(f"{len(ct)} -> {len(c1)} -> {len(d1)} + {len(d2)} Restored: {same_string} Compressed: {fit}\n")
    return se, shannon_entropy(c1), len(ct) - len(c1), same_string, messages


def _benchmark_batch(batch):
    return [_benchmark_case(job) for job in batch]


def _benchmark_jobs(repeats, length_com, entropy_lvl, batch_size):
    for first in range(0, repeats, batch_size):
        yield ([(i, length_com, entropy_lvl)
                for i in range(first, min(first + batch_size, repeats))],
               min(batch_size, repeats - first))


def benchmark(workers=1, length_com=256, entropy_lvl=0.98, repeats=200):
    """Run a Bernoulli benchmark with the specified source parameters."""
    # With short blocks, empirical entropy has a discrete set of values.
    # Some (length, target entropy) pairs cannot satisfy the legacy +/-0.03
    # acceptance window; fail fast rather than loop forever.
    if entropy_lvl < 0.1 or length_com < 256:
        closest_error = min(
            abs(binary_entropy(ones / length_com) - entropy_lvl)
            for ones in range(length_com + 1)
        )
        if closest_error > 0.03 + 1e-12:
            raise ValueError(
                f"Target entropy {entropy_lvl} cannot be matched within 0.03 "
                f"by any empirical {length_com}-bit Bernoulli sequence; "
                f"closest absolute difference is {closest_error:.6f}. "
                "Select a different length or target entropy."
            )
    timer_start = datetime.now()
    print("Start:", timer_start.strftime("%Y/%m/%d %H:%M:%S"))

    gain_sum = ent_in_sum = ent_out_sum = 0
    success = zero_gain = total_success_processes = 0
    print("Analyzed bit string length", length_com, "entropy level of", entropy_lvl, "number of repetitions", repeats)

    if workers == 1:
        outcomes = (_benchmark_case((i, length_com, entropy_lvl))
                    for i in range(repeats))
    else:
        # Batch short trials to amortize inter-process overhead.
        pool = ProcessPoolExecutor(max_workers=workers)
        batch_size = max(1, min(64, math.ceil(repeats / (workers * 4))))
        jobs = _benchmark_jobs(repeats, length_com, entropy_lvl, batch_size)
        outcomes = (result for batch, _ in ordered_parallel_results(
            pool, _benchmark_batch, jobs, max_in_flight=max(2, 2 * workers))
                    for result in batch)

    try:
        for se, compressed_entropy, gain, restored, messages in outcomes:
            for message in messages:
                print(message)
            ent_in_sum += se
            ent_out_sum += compressed_entropy
            gain_sum += gain
            total_success_processes += int(restored)
            if gain > 0:
                success += 1
            elif gain == 0:
                zero_gain += 1
    finally:
        if workers > 1:
            pool.shutdown(wait=True)

    total_time = datetime.now() - timer_start
    print('\n\nA bit sequence length of', length_com, 'was analyzed for an entropy level of',entropy_lvl, 'and', repeats, 'repetitions.')
    print('Elapsed time:', total_time, '--> Avg time:', total_time / repeats)
    print("Avg input entropy:", ent_in_sum / repeats)
    print("Avg compressed entropy:", ent_out_sum / repeats)
    print('Compression ratio:', (repeats * length_com) / ((repeats * length_com) - gain_sum))
    print('Compression saving (%):',(1 - ((repeats * length_com) - gain_sum) / (repeats * length_com)) * 100)
    print('Avg compression gain (bits):', gain_sum / repeats)
    print('Avg compressed size (bits):', length_com - (gain_sum / repeats))
    print('Total gain:', gain_sum, 'out of', repeats * length_com, 'bits')
    print('Total processed :', total_success_processes, 'out of', repeats, 'patterns')
    print('Successes (reduced bitlength):', success, 'patterns')
    print('Zero gain (unchanged bitlength):', zero_gain, 'patterns')
    print('Failures (increased bitlength):', repeats - success - zero_gain, 'patterns')

def self_test():
    """Test exact compatibility with the 12 original mode maps and decoding.

    Run with: python BitHEL_Bernoulli_Fast_Test_v_0_1_1.py --self-test
    Normal execution and all existing benchmark print messages are unchanged.
    """
    labels = ('00', '01', '10', '11')
    codes = ('010', '011', '1001', '1000', '0000', '0001',
             '0010', '0011', '1100', '1101', '1110', '1111',
             '10100', '10101', '10110', '10111')
    reference = []
    for a, b, c, d in list(permutations(labels))[::2]:
        pats = (a+a, a+b, a+c, a+d, b+a, b+b, b+c, b+d,
                c+a, c+b, d+a, d+b, c+c, c+d, d+c, d+d)
        reference.append(dict(zip(pats, codes)))

    rng = random.Random(1729)
    cases = 0
    sizes = tuple(range(0, 65)) + (127, 128, 129, 255, 256,
                                     257, 258, 259, 511, 512, 1024)
    for n in sizes:
        samples = ('0'*n, '1'*n, ('01'*((n+1)//2))[:n],
                   ''.join(str(rng.getrandbits(1)) for _ in range(n)),
                   ''.join('1' if rng.random()<0.02 else '0'
                           for _ in range(n)),
                   ''.join('1' if rng.random()<0.98 else '0'
                           for _ in range(n)))
        for raw in samples:
            best = '11' + raw
            best_len = n - 2
            full_bits = n & ~3
            for mode, mp in enumerate(reference):
                payload = (''.join(mp[raw[i:i+4]]
                                   for i in range(0, full_bits, 4))
                           + raw[full_bits:])
                if len(payload) < best_len:
                    best = f'{mode:04b}' + payload
                    best_len = len(payload)

            compressed = compress_bits_ba(bitarray(raw), n)
            if compressed.to01() != best:
                raise AssertionError(f'Encoded bitstream mismatch at {n} bits')
            padding = bitarray(''.join(str(rng.getrandbits(1))
                                       for _ in range(rng.randrange(0, 33))))
            recovered, rest = decompress_bits_ba(compressed + padding, n)
            if recovered.to01() != raw or rest != padding:
                raise AssertionError(f'Round-trip mismatch at {n} bits')
            cases += 1
    print(f'Self-test passed: {cases} encoding, decoding and padding cases')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Bit-level compression benchmark")
    parser.add_argument("--mode", choices=CPU_MODES, default=HARDWARE_COMPRESSION_MODE)
    parser.add_argument("--threads", type=int, default=CUSTOM_THREADS,
                        help="Number of logical CPU workers in custom mode")
    parser.add_argument('--length-com', type=int, default=256,
                        help='Source block size in bits (default: 256)')
    parser.add_argument('--entropy', type=float, default=0.98,
                        help='Target binary Shannon entropy, 0 to 1 (default: 0.98)')
    parser.add_argument('--repeats', type=int, default=200,
                        help='Number of independent test blocks (default: 200)')
    parser.add_argument("--self-test", action="store_true",
                        help="Verify bitstream compatibility and exact decoding")
    args = parser.parse_args()
    if args.length_com <= 0:
        parser.error('--length-com must be a positive integer')
    if not math.isfinite(args.entropy) or not 0.0 <= args.entropy <= 1.0:
        parser.error('--entropy must be between 0.0 and 1.0')
    if args.repeats <= 0:
        parser.error('--repeats must be a positive integer')
    workers, available = select_worker_count(args.mode, args.threads)
    print_hardware_mode(args.mode, workers, available)
    if args.self_test:
        self_test()
    else:
        try:
            benchmark(workers=workers, length_com=args.length_com,
                      entropy_lvl=args.entropy, repeats=args.repeats)
        except ValueError as exc:
            parser.error(str(exc))
