from enum import IntEnum
from typing import Optional, List, TypedDict, Tuple

class ArrayType(IntEnum):
    Float32Array = 10
    Float64Array = 11
    Uint8Array = 3
    Uint16Array = 101
    Uint32Array = 7
    Uint64Array = 100


def type_bytes(type: ArrayType) -> int:
    if type == ArrayType.Uint8Array:
        return 1
    elif type == ArrayType.Uint16Array:
        return 2
    elif type in (ArrayType.Uint32Array, ArrayType.Float32Array):
        return 4
    elif type in (ArrayType.Uint64Array, ArrayType.Float64Array):
        return 8
    else:
        return 0


class FaceCompression(IntEnum):
    None_ = 0
    FaceRearranging = 1  # Assuming sequential, adjust if needed


class VertexCompression(IntEnum):
    None_ = 0
    VertexReordering = 1
    PointQuantization = 2  # Assuming sequential, adjust if needed


class DataObject(TypedDict):
    name: str
    xform: Tuple[float, ...]  # Equivalent to Float64Array


class Image(TypedDict):
    data: bytes
    width: int
    height: int
    channels: int
    flip_y: bool


class Geometry(TypedDict):
    vertices: Tuple[float, ...]  # Float32Array
    faces: Tuple[int, ...]  # Uint32Array
    vcolors: Optional[bytes]  # Uint8Array
    vuvs: Optional[Tuple[float, ...]]  # Float32Array
    fuvs: Optional[Tuple[float, ...]]  # Float32Array
    ftextureIndices: Optional[Tuple[int, ...]]  # Uint32Array


class PointCloudEntity(TypedDict):
    name: str
    points: Tuple[float, ...]
    colors: Optional[bytes]
    normals: Optional[Tuple[float, ...]]
    scanResolutions: Optional[bytes]
    xform: Tuple[float, ...]


class PolylineEntity(TypedDict):
    name: str
    polylinePoints: Tuple[float, ...]  # Float32Array
    xform: Tuple[float, ...]  # Float64Array


class TriangleMeshEntity(TypedDict):
    name: str
    vertices: Tuple[float, ...]  # Float32Array
    faces: Tuple[int, ...]  # Uint32Array
    vcolors: Optional[bytes]  # Uint8Array
    vuvs: Optional[Tuple[float, ...]]  # Float32Array
    vscanMaterials: Optional[bytes]  # Uint8Array
    vcurvatures: Optional[Tuple[float, ...]]  # Float32Array
    fuvs: Optional[Tuple[float, ...]]  # Float32Array
    ftextureIndices: Optional[Tuple[int, ...]]  # Uint32Array
    textures: Optional[List[Image]]
    xform: Tuple[float, ...]  # Float64Array
