import struct
from typing import Union, List, Optional
import numpy as np

import lz4.block as lz4

from .type import ArrayType, type_bytes, Image


class InputArrayStream:
    def __init__(self, buffer: bytes):
        self._buffer = buffer
        self._chunk_end_positions: List[int] = []
        self._chunk_version = 0
        self._position: int = 0

    def check_valid_chunk(self, id: Union[int, List[int], str], version: int = 1) -> bool:
        position = self._position

        self.seek(12)

        valid = False
        if isinstance(id, int):
            number_id = self.read_uint32()
            valid = id == 0 or number_id == id
        elif isinstance(id, str):
            string_id = self.read_string()
            valid = len(id) == 0 or string_id == id
        else:
            uuid0 = self.read_uint64()
            uuid1 = self.read_uint64()
            valid = (id[0] == 0 and id[1] == 0) or (uuid0 == id[0] and uuid1 == id[1])

        chunk_version = self.read_uint32()
        valid = valid and chunk_version <= version

        self._position = position

        return valid

    def chunk_version(self) -> int:
        return self._chunk_version

    def close_chunk(self):
        popped = self._chunk_end_positions.pop()
        if self._position != popped:
            self._position = popped
        self._chunk_version = 0

    def eof(self) -> bool:
        return self._position >= len(self._buffer)

    def length(self) -> int:
        return len(self._buffer)

    def open_chunk(self, id: Union[int, List[int], str] = -1, version: int = 1) -> bool:
        self.read_uint32()  # type

        if id == -1:
            self._chunk_end_positions.append(self.read_uint64() + self.position())
            return True

        self._chunk_end_positions.append(self.position() + self.read_uint64())

        if isinstance(id, int):
            number_id = self.read_uint32()
            if id != 0 and number_id != id:
                return False
        elif isinstance(id, str):
            string_id = self.read_string()
            if len(id) > 0 and string_id != id:
                return False
        else:
            uuid0 = self.read_uint64()
            uuid1 = self.read_uint64()
            if (id[0] != 0 or id[1] != 0) and (uuid0 != id[0] or uuid1 != id[1]):
                return False

        self._chunk_version = self.read_uint32()
        if self._chunk_version > version:
            return False

        return True

    def position(self) -> int:
        return self._position

    def read_and_decompress(self, count: int, stride: int) -> bytes:
        self.read_uint32()  # compressionMethod

        block_length = self.read_uint32()
        block_count = self.read_uint32()

        length = count * stride
        buffer = bytearray(length)

        offset = 0
        for i in range(block_count):
            compressed_length = self.read_uint32()
            compressed = self.read_uint8_array(compressed_length)

            decompressed_max_length = block_length if i + 1 < block_count else length - block_length * i
            decompressed = lz4.decompress(compressed, uncompressed_size=decompressed_max_length)
            decompressed_length = len(decompressed)

            buffer[offset : offset + decompressed_length] = decompressed[:decompressed_length]
            offset += decompressed_length

        if stride == 1:
            return bytes(buffer)

        # Vectorized rearrangement using NumPy
        buffer_np = np.frombuffer(buffer, dtype=np.uint8)
        arranged_np = np.zeros_like(buffer_np)

        for n in range(block_count):
            target_position = block_length * n
            target_length = block_length if n + 1 < block_count else length - target_position
            sub_count = target_length // stride

            block_slice = slice(target_position, target_position + target_length)
            block_data = buffer_np[block_slice].reshape(stride, sub_count)

            arranged_np[block_slice] = block_data.T.flatten()

        return arranged_np.tobytes()

    def read_bitmap(self) -> Image:
        channel = self.read_uint32()
        width = self.read_uint32()
        height = self.read_uint32()
        self.read_uint32()  # bpp
        self.read_uint32()  # source step bytes
        data = self.read_vector_legacy(ArrayType.Uint8Array, 1)

        return Image(data, width, height, channel, True)

    def read_bitset(self):
        self.read_uint32()
        packets = self.read_vector_legacy(ArrayType.Uint64Array, 1)
        # bitset.construct(count, std::move(packets));
        return packets

    def read_boolean(self) -> bool:
        return bool(self.read_byte())

    def read_byte(self) -> int:
        value = self._buffer[self._position]
        self._position += 1
        return value

    def read_double(self) -> float:
        value = struct.unpack_from("<d", self._buffer, self._position)[0]
        self._position += 8
        return value

    def read_float(self) -> float:
        value = struct.unpack_from("<f", self._buffer, self._position)[0]
        self._position += 4
        return value

    def read_float32_array(self, length: int):
        byte_length = length * type_bytes(ArrayType.Float32Array)
        buffer_slice = self._buffer[self._position : self._position + byte_length]
        self._position += byte_length
        return struct.unpack_from("<" + "f" * length, buffer_slice)

    def read_float64_array(self, length: int):
        byte_length = length * type_bytes(ArrayType.Float64Array)
        buffer_slice = self._buffer[self._position : self._position + byte_length]
        self._position += byte_length
        return struct.unpack_from("<" + "d" * length, buffer_slice)

    def read_int64(self) -> int:
        value = struct.unpack_from("<q", self._buffer, self._position)[0]
        self._position += 8
        return value

    def read_jpeg(self) -> Image:
        buffer = self.read_vector_legacy(ArrayType.Uint8Array, 1)
        import jpeg4py as jpeg  # [biteAssembly] 텍스처가 있을 때만 필요하도록 지연 import
        image = jpeg.JPEG(bytes(buffer))
        image_data = image.decode(pixfmt=jpeg.TJPF_RGB)
        width = image.width
        height = image.height
        return Image(image_data, width, height, 3, True)

    def read_string(self, length: Optional[int] = None) -> str:
        if length is None:
            length = self.read_uint64()
        array = self.read_uint8_array(length)
        return array.decode("utf-8")

    def read_timestamp(self, use_chunk: bool = True) -> int:
        if use_chunk:
            self.open_chunk("Timestamping")
        timestamp = self.read_uint64()
        if use_chunk:
            self.close_chunk()
        return timestamp

    def read_u16_string(self, length: Optional[int] = None) -> str:
        if length is None:
            length = self.read_uint32()
        array = self.read_uint16_array(length)
        return "".join(chr(x) for x in array)

    def read_uint8_array(self, length: int) -> bytes:
        byte_length = length * type_bytes(ArrayType.Uint8Array)
        buffer_slice = self._buffer[self._position : self._position + byte_length]
        self._position += byte_length
        return buffer_slice

    def read_uint16_array(self, length: int):
        byte_length = length * type_bytes(ArrayType.Uint16Array)
        buffer_slice = self._buffer[self._position : self._position + byte_length]
        self._position += byte_length
        return struct.unpack_from("<" + "H" * length, buffer_slice)

    def read_uint32(self) -> int:
        value = struct.unpack_from("<I", self._buffer, self._position)[0]
        self._position += 4
        return value

    def read_uint32_array(self, length: int):
        byte_length = length * type_bytes(ArrayType.Uint32Array)
        buffer_slice = self._buffer[self._position : self._position + byte_length]
        self._position += byte_length
        return struct.unpack_from("<" + "I" * length, buffer_slice)

    def read_uint64(self) -> int:
        value = struct.unpack_from("<Q", self._buffer, self._position)[0]
        self._position += 8
        return value

    def read_uint64_array(self, length: int):
        byte_length = length * type_bytes(ArrayType.Uint64Array)
        buffer_slice = self._buffer[self._position : self._position + byte_length]
        self._position += byte_length
        return struct.unpack_from("<" + "Q" * length, buffer_slice)

    def read_vector(self, type: ArrayType, components: int):
        count = self.read_int64()

        result = None
        if count >= 0:
            stride = type_bytes(type) * components
            if type == ArrayType.Uint8Array:
                result = self.read_uint8_array(count * components)
            elif type == ArrayType.Uint32Array:
                result = self.read_uint32_array(count * components)
            elif type == ArrayType.Float32Array:
                result = self.read_float32_array(count * components)
            elif type == ArrayType.Float64Array:
                result = self.read_float64_array(count * components)
            else:
                result = self.read_uint8_array(count * components)
        else:
            stride = type_bytes(type) * components
            decompressed = self.read_and_decompress(-count, stride)
            if type == ArrayType.Uint8Array:
                result = decompressed
            elif type == ArrayType.Uint32Array:
                result = struct.unpack_from("<" + "I" * (len(decompressed) // 4), decompressed)
            elif type == ArrayType.Float32Array:
                result = struct.unpack_from("<" + "f" * (len(decompressed) // 4), decompressed)
            elif type == ArrayType.Float64Array:
                result = struct.unpack_from("<" + "d" * (len(decompressed) // 8), decompressed)
            else:
                result = decompressed

        return result

    def read_vector_legacy(self, type: ArrayType, components: int, decompress: bool = False):
        count = self.read_uint32()

        result = None
        if decompress:
            stride = self.read_uint32()
            decompressed = self.read_and_decompress(count, stride)
            if type == ArrayType.Uint8Array:
                result = decompressed
            elif type == ArrayType.Uint32Array:
                result = struct.unpack_from("<" + "I" * (len(decompressed) // 4), decompressed)
            elif type == ArrayType.Uint64Array:
                result = struct.unpack_from("<" + "Q" * (len(decompressed) // 8), decompressed)
            elif type == ArrayType.Float32Array:
                result = struct.unpack_from("<" + "f" * (len(decompressed) // 4), decompressed)
            elif type == ArrayType.Float64Array:
                result = struct.unpack_from("<" + "d" * (len(decompressed) // 8), decompressed)
            else:
                result = decompressed
        else:
            if type == ArrayType.Uint8Array:
                result = self.read_uint8_array(count * components)
            elif type == ArrayType.Uint32Array:
                result = self.read_uint32_array(count * components)
            elif type == ArrayType.Uint64Array:
                result = self.read_uint64_array(count * components)
            elif type == ArrayType.Float32Array:
                result = self.read_float32_array(count * components)
            elif type == ArrayType.Float64Array:
                result = self.read_float64_array(count * components)
            else:
                result = self.read_uint8_array(count * components)

        return result

    def seek(self, offset: int):
        self._position += offset

    def set_position(self, position: int):
        self._position = position

    def skip_chunk(self, id: Union[int, List[int], str] = -1, version: int = 1):
        self.open_chunk(id, version)
        self.close_chunk()
