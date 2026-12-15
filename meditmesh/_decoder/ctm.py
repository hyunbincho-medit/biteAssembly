import numpy as np

from . import lzma_module as lzma
from .input_array_stream import InputArrayStream
from .type import Geometry


class CompressionMethod:
    RAW = 0x00574152
    MG1 = 0x0031474D
    MG2 = 0x0032474D


class VertexAttributeName:
    Color = "Vertex Color"
    UV = "Vertex UV"


def read_header(stream: InputArrayStream):
    stream.read_uint32()  # magic "OCTM"
    stream.read_uint32()  # fileFormat
    compression_method = stream.read_uint32()
    if compression_method != CompressionMethod.MG1:
        raise ValueError("Unsupported compression method")
    vertex_count = stream.read_uint32()
    triangle_count = stream.read_uint32()
    uv_map_count = stream.read_uint32()
    attr_map_count = stream.read_uint32()
    stream.read_uint32()  # flags
    stream.read_string(stream.read_uint32())  # comment

    return (vertex_count, triangle_count, uv_map_count, attr_map_count)


def read_indices(stream: InputArrayStream, fcount: int):
    stream.read_uint32()  # "INDX"
    size = stream.read_uint32()

    out_bytes = bytearray(fcount * 3 * 4)
    decompressed = lzma.decompress(stream, len(out_bytes), size)
    lzma.fill_interleaved(out_bytes, decompressed, count=3, item_count=fcount)
    indices = memoryview(out_bytes).cast("I")

    # restore indices
    indices[1] += indices[0]
    indices[2] += indices[0]
    for i in range(1, len(indices) // 3):
        indices[i * 3] += indices[(i - 1) * 3]
        indices[i * 3 + 2] += indices[i * 3]
        if indices[i * 3] == indices[(i - 1) * 3]:
            indices[i * 3 + 1] += indices[(i - 1) * 3 + 1]
        else:
            indices[i * 3 + 1] += indices[i * 3]

    return indices


def read_vertices(stream: InputArrayStream, vcount: int):
    stream.read_uint32()  # "VERT"
    size = stream.read_uint32()

    out_bytes = bytearray(vcount * 3 * 4)
    decompressed = lzma.decompress(stream, len(out_bytes), size)
    lzma.fill_interleaved(out_bytes, decompressed, count=1, item_count=vcount * 3)
    vertices = memoryview(out_bytes).cast("f")

    return vertices


def read_vertex_uvs(stream: InputArrayStream, vcount: int):
    stream.read_uint32()  # "TEXC"
    name = stream.read_string(stream.read_uint32())  # filename
    if name != VertexAttributeName.UV:
        raise ValueError("Unsupported attribute")
    size = stream.read_uint32()

    out_bytes = bytearray(vcount * 2 * 4)
    decompressed = lzma.decompress(stream, len(out_bytes), size)
    lzma.fill_interleaved(out_bytes, decompressed, count=2, item_count=vcount)
    uvs = memoryview(out_bytes).cast("f")

    return uvs


def read_vertex_colors(stream: InputArrayStream, vcount: int):
    stream.read_uint32()  # "ATTR"
    name = stream.read_string(stream.read_uint32())  # filename
    if name != VertexAttributeName.Color:
        raise ValueError("Unsupported attribute")
    size = stream.read_uint32()

    out_bytes = bytearray(vcount * 4 * 4)
    decompressed = lzma.decompress(stream, len(out_bytes), size)
    lzma.fill_interleaved(out_bytes, decompressed, count=4, item_count=vcount)
    fcolors = np.frombuffer(out_bytes, dtype=np.float32).reshape(vcount, 4)

    icolors = (fcolors[:, :3] * 255).round().astype(np.uint8).tobytes()

    return icolors


def read_geometry(stream: InputArrayStream) -> Geometry:
    vertex_count, triangle_count, uv_map_count, attr_map_count = read_header(stream)

    if vertex_count == 0 or triangle_count == 0 or uv_map_count > 1 or attr_map_count > 1:
        raise ValueError("Invalid file format")

    faces = read_indices(stream, triangle_count)
    vertices = read_vertices(stream, vertex_count)
    vuvs = read_vertex_uvs(stream, vertex_count) if uv_map_count else None
    vcolors = read_vertex_colors(stream, vertex_count) if attr_map_count else None

    return {"vertices": vertices, "faces": faces, "vcolors": vcolors, "vuvs": vuvs}
