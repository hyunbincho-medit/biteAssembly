import sys, lzma as lzma_core, numpy as np

from .input_array_stream import InputArrayStream

is_little_endian = sys.byteorder == "little"


def fill_interleaved(out_bytes: bytearray, decompressed: bytes, count: int, item_count: int):
    out_np = np.frombuffer(out_bytes, dtype=np.uint8)
    decomp_np = np.frombuffer(decompressed, dtype=np.uint8).reshape(4, count, item_count)

    if is_little_endian:
        for byte_idx in range(4):
            b = 3 - byte_idx
            for comp in range(count):
                sub = decomp_np[byte_idx, comp, :]
                base = comp * 4 + b
                out_np[base :: 4 * count] = sub
    else:
        for byte_idx in range(4):
            b = byte_idx
            for comp in range(count):
                sub = decomp_np[byte_idx, comp, :]
                base = comp * 4 + b
                out_np[base :: 4 * count] = sub


def decompress(in_stream: InputArrayStream, out_size: int, in_size: int):
    value = in_stream.read_byte()
    lc = value % 9
    value = value // 9
    lp = value % 5
    pb = value // 5

    dict_size = in_stream.read_byte()
    dict_size |= in_stream.read_byte() << 8
    dict_size |= in_stream.read_byte() << 16
    dict_size += in_stream.read_byte() * 16777216

    compressed_data = in_stream.read_uint8_array(in_size)

    filters = [{"id": lzma_core.FILTER_LZMA1, "lc": lc, "lp": lp, "pb": pb, "dict_size": dict_size}]

    lzma_decompressor = lzma_core.LZMADecompressor(format=lzma_core.FORMAT_RAW, filters=filters)
    decompressed = lzma_decompressor.decompress(compressed_data, max_length=out_size)

    return decompressed
