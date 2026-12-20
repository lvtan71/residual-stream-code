"""Analytical scenarios and a separate host copy/read benchmark."""
import os
import random
import sys
import tempfile
from statistics import median
from time import perf_counter

# Name, nominal active billions, layers, width, BF16 values/layer/token
MODELS = [("L8", 8, 32, 4096, 2 * 8 * 128),
          ("L70", 70, 80, 8192, 2 * 8 * 128),
          ("V3", 37, 61, 7168, 512 + 64)]
TIERS = {"PCIe": 52, "RDMA": 40, "NVMe": 10, "C2C": 400, "Busy": 1}
PEAK, MFU = 989 * 10**12, .4
RATE = round(PEAK * MFU)
SUFFIX = .010


def first_win(size, linear, quad, bw):
    """Smallest positive integer L with strictly faster loading."""
    return max(1, (size * RATE - linear * bw) // (quad * bw) + 1)


def model():
    print(f"peak={PEAK/1e12:g}TF/s MFU={MFU} suffix={SUFFIX*1000:g}ms",
          "PCIe5x16=52 RDMA400=40 NVMe5=10 C2C=400 Busy=1 GB/s")
    print("model bytes/token tier first_win L prefill_ms load_ms ratio block_ms pipe_ms")
    for name, billions, layers, width, values in MODELS:
        size = layers * values * 2
        linear = 2 * billions * 10**9
        quad = 4 * layers * width
        for tier, gb in TIERS.items():
            bw = gb * 10**9
            first = first_win(size, linear, quad, bw)
            for length in (1024, 4096, 8192, 16384, 32768, 65536, 131072):
                prefill = length * (linear + quad * length) / RATE
                load = length * size / bw
                block = load + SUFFIX
                pipe = max(load, SUFFIX) + min(load, SUFFIX) / layers
                print(name, size, tier, first, length, f"{prefill*1000:.3f}",
                      f"{load*1000:.3f}", f"{prefill/load:.4f}",
                      f"{block*1000:.3f}", f"{pipe*1000:.3f}")

    print("L8 fixed compute at 1 GB/s: bytes/token first_win")
    for size in (131072, 65536):
        print(size, first_win(size, 16 * 10**9, 4 * 32 * 4096, 10**9))


def bench():
    import fcntl
    rng = random.Random(7)
    total = 128 * 1024**2
    data = rng.randbytes(total)
    view = memoryview(data)
    with tempfile.TemporaryFile(dir=".") as file:
        fd = file.fileno()
        mode = "buffered"
        if sys.platform == "darwin":
            fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", 48), 1)
            mode = "F_NOCACHE"
        file.write(data)
        file.flush()
        os.fsync(fd)
        print("128 MiB x 5 median GB/s", mode)
        print("source packed_1MiB shuffled_64KiB")
        for source in ("RAM", "pread"):
            rates = []
            for tokens in (256, 16):
                size = tokens * 4096
                offsets = list(range(0, total, size))
                if tokens == 16:
                    rng.shuffle(offsets)
                times = []
                for _ in range(5):
                    start = perf_counter()
                    for pos in offsets:
                        if source == "RAM":
                            chunk = bytes(view[pos:pos + size])
                        else:
                            chunk = os.pread(fd, size, pos)
                        assert len(chunk) == size
                        del chunk
                    times.append(perf_counter() - start)
                rates.append(total / median(times) / 1e9)
            print(source, *(f"{rate:.3f}" for rate in rates))


if __name__ == "__main__":
    model()
    bench()
