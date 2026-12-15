from typing import Tuple, Optional, List, Dict
import numpy as np

from .input_array_stream import InputArrayStream
from .type import ArrayType, FaceCompression, VertexCompression, PointCloudEntity, PolylineEntity, TriangleMeshEntity


def read_attribute(stream: InputArrayStream) -> Dict[str, any]:
    stream.open_chunk("Attribute", 2)

    type = stream.read_uint32()
    components = stream.read_uint32()
    stream.seek(1)  # corner, Boolean
    name = stream.read_string()

    attribute = stream.read_vector(type, components)

    stream.read_timestamp(False)
    stream.close_chunk()

    return {"name": name, "attribute": attribute}


def read_and_order_points(stream: InputArrayStream) -> Tuple[float, ...]:
    stream.open_chunk("VertexSequencer")
    points = stream.read_vector(ArrayType.Float32Array, 3)
    stream.close_chunk()

    return points


def read_and_decode_points(stream: InputArrayStream) -> Tuple[float, ...]:
    stream.open_chunk("PointQuantizer")

    precision = min(stream.read_uint32(), 23)
    volume_offset1 = stream.read_uint32()
    max_dimension = stream.read_double()
    lower_x = stream.read_double()
    lower_y = stream.read_double()
    lower_z = stream.read_double()

    volume_offset2 = volume_offset1 << 1
    volume_divisions = 1 << (volume_offset1 - 1)
    volume_mask = (1 << volume_offset1) - 1

    cell_divisions = 1 << precision
    cell_size = max_dimension / volume_divisions

    keycounts = np.array(stream.read_vector(ArrayType.Uint32Array, 2), dtype=np.uint32)
    qpoints = np.array(stream.read_vector(ArrayType.Uint32Array, 3), dtype=np.uint32)

    if len(qpoints) == 0:
        stream.close_chunk()
        return tuple()

    # Extract keys and counts
    keys = keycounts[::2]
    counts = keycounts[1::2]

    # Repeat keys based on counts
    expanded_keys = np.repeat(keys, counts)

    # Compute dx, dy, dz vectorized
    dx = expanded_keys & volume_mask
    dy = (expanded_keys >> volume_offset1) & volume_mask
    dz = (expanded_keys >> volume_offset2) & volume_mask

    # Reshape qpoints into qx, qy, qz
    qx = qpoints[::3]
    qy = qpoints[1::3]
    qz = qpoints[2::3]

    # Decode vectorized
    x = (qx / cell_divisions + dx) * cell_size + lower_x
    y = (qy / cell_divisions + dy) * cell_size + lower_y
    z = (qz / cell_divisions + dz) * cell_size + lower_z

    has_sequence_restore_info = stream.read_boolean()
    if has_sequence_restore_info:
        new2old = np.array(stream.read_vector(ArrayType.Uint32Array, 1), dtype=np.uint32)
        # Create flat points array and assign using indices
        points = np.zeros(len(qpoints), dtype=np.float64)
        idx = new2old * 3
        points[idx] = x
        points[idx + 1] = y
        points[idx + 2] = z
    else:
        # Interleave x, y, z directly
        points = np.empty(len(qpoints), dtype=np.float64)
        points[::3] = x
        points[1::3] = y
        points[2::3] = z

    stream.close_chunk()

    return tuple(points)


def read_point_list_buffers(stream: InputArrayStream) -> Dict[str, any]:
    stream.open_chunk("PointList", 2)
    chunk_version = stream.chunk_version()

    stream.read_timestamp(False)
    stream.skip_chunk("IndexSet", 2)  # vidset

    if chunk_version == 1:
        points = stream.read_vector(ArrayType.Float32Array, 3)
    else:
        vertex_compression = stream.read_uint32()
        if vertex_compression == VertexCompression.VertexReordering:
            points = read_and_order_points(stream)
        elif vertex_compression == VertexCompression.PointQuantization:
            points = read_and_decode_points(stream)
        elif vertex_compression == VertexCompression.None_:
            points = stream.read_vector(ArrayType.Float32Array, 3)
        else:
            raise ValueError("cannot decode the specified compression method.")

    colors: Optional[bytes] = None
    normals: Optional[Tuple[float, ...]] = None
    scan_resolutions: Optional[bytes] = None
    scan_materials: Optional[bytes] = None
    curvatures: Optional[Tuple[float, ...]] = None

    attribute_count = stream.read_uint32()
    for i in range(attribute_count):
        stream.open_chunk([0, 0])
        stream.read_uint32()  # storeId
        attr = read_attribute(stream)
        name = attr["name"]
        attribute = attr["attribute"]
        if name == "#vertex-colors#":
            if isinstance(attribute, tuple) and all(isinstance(x, float) for x in attribute):
                attr_np = np.array(attribute, dtype=np.float32)
                colors = (attr_np * 255).round().astype(np.uint8).tobytes()
            else:
                colors = attribute
        elif name == "#vertex-normals#":
            normals = attribute
        elif name == "#vertex-scan-resolution#":
            scan_resolutions = attribute
        elif name == "#vertex-scan-material#":
            scan_materials = attribute
        elif name == "#vertex-curvatures#":
            curvatures = attribute
        stream.close_chunk()

        stream.read_uint32()  # index

    stream.close_chunk()

    return {
        "points": points,
        "colors": colors,
        "normals": normals,
        "scanResolutions": scan_resolutions,
        "scanMaterials": scan_materials,
        "curvatures": curvatures,
    }


def read_and_decode_faces(stream: InputArrayStream) -> Tuple[int, ...]:
    stream.open_chunk("FaceSequencer")

    faces = stream.read_vector(ArrayType.Uint32Array, 3)
    if len(faces) >= 3:
        faces_arr = np.array(faces, dtype=np.uint32)
        a = faces_arr[::3]
        b = faces_arr[1::3]
        c = faces_arr[2::3]

        v0 = np.cumsum(a)
        v2 = v0 + c

        # Compute v1 using vectorized segmented cumsum without loops or Pandas
        changes = np.zeros(len(a), dtype=bool)
        changes[0] = True
        changes[1:] = a[1:] > 0
        starts = np.where(changes)[0]
        ends = np.append(starts[1:], len(a))
        group_lengths = ends - starts
        start_for_each = np.repeat(starts, group_lengths)

        cum_b = np.cumsum(b)
        sub = np.where(start_for_each > 0, cum_b[start_for_each - 1], 0)
        segment_cum_b = cum_b - sub
        v1 = segment_cum_b + v0[start_for_each]

        # Assign back
        faces_arr[::3] = v0
        faces_arr[1::3] = v1
        faces_arr[2::3] = v2

        faces = tuple(faces_arr)

    stream.close_chunk()

    return faces


def read_triangle_list_buffers(stream: InputArrayStream) -> Dict[str, any]:
    stream.open_chunk("TriangleList", 2)
    chunk_version = stream.chunk_version()

    point_list_buffers = read_point_list_buffers(stream)

    stream.skip_chunk("IndexSet", 2)  # fidset

    if chunk_version == 1:
        faces = stream.read_vector(ArrayType.Uint32Array, 3)
    else:
        face_compression = stream.read_uint32()
        if face_compression == FaceCompression.FaceRearranging:
            faces = read_and_decode_faces(stream)
        elif face_compression == FaceCompression.None_:
            faces = stream.read_vector(ArrayType.Uint32Array, 3)
        else:
            raise ValueError("cannot decode the specified compression method.")

    stream.close_chunk()

    return {
        "vertices": point_list_buffers["points"],
        "vcolors": point_list_buffers["colors"],
        "vscanMaterials": point_list_buffers["scanMaterials"],
        "vcurvatures": point_list_buffers["curvatures"],
        "faces": faces,
    }


def read_triangle_mesh_entity(stream: InputArrayStream) -> TriangleMeshEntity:
    stream.open_chunk("TriangleMeshf")

    name = stream.read_string()
    stream.read_timestamp()
    stream.skip_chunk("PropertyOwnable")
    xform = stream.read_float64_array(16)
    stream.skip_chunk("Appearance")

    stream.open_chunk("TriangleMesh")
    triangle_list_buffers = read_triangle_list_buffers(stream)
    stream.close_chunk()

    stream.close_chunk()

    vertices = triangle_list_buffers["vertices"]
    faces = triangle_list_buffers["faces"]
    vcolors = triangle_list_buffers.get("vcolors")
    vscan_materials = triangle_list_buffers.get("vscanMaterials")
    vcurvatures = triangle_list_buffers.get("vcurvatures")

    return {
        "name": name,
        "vertices": vertices,
        "faces": faces,
        "vcolors": vcolors,
        "vscanMaterials": vscan_materials,
        "vcurvatures": vcurvatures,
        "xform": xform,
    }


def read_point_cloud_entity(stream: InputArrayStream) -> PointCloudEntity:
    stream.open_chunk("PointCloudf")

    name = stream.read_string()
    stream.read_timestamp()
    stream.skip_chunk("PropertyOwnable")
    xform = stream.read_float64_array(16)
    stream.skip_chunk("Appearance")
    point_list_buffers = read_point_list_buffers(stream)

    stream.close_chunk()

    return {
        "name": name,
        "points": point_list_buffers["points"],
        "colors": point_list_buffers["colors"],
        "normals": point_list_buffers["normals"],
        "scanResolutions": point_list_buffers["scanResolutions"],
        "xform": xform,
    }


def read_polyline_entity(stream: InputArrayStream) -> PolylineEntity:
    stream.open_chunk("Polyline")

    name = stream.read_string()
    stream.read_timestamp()
    stream.skip_chunk("PropertyOwnable")
    xform = stream.read_float64_array(16)
    stream.skip_chunk("Appearance")
    polyline_points = stream.read_vector(ArrayType.Float64Array, 3)

    stream.close_chunk()

    return {
        "name": name,
        "polylinePoints": polyline_points,
        "xform": xform,
    }


def to_uint32(char: str) -> int:
    code = ord(char)
    low = code & 0xFF
    high = (code >> 8) & 0xFF
    return low | (high << 8)


def ordering_marker_le(a: str, b: str, c: str, d: str) -> int:
    return to_uint32(a) | (to_uint32(b) << 8) | (to_uint32(c) << 16) | (to_uint32(d) << 24)


MARKER = ordering_marker_le("C", "e", "l", "f")

FILE_VERSION = 1


def identify_geometry(bytes_: bytes) -> str:
    stream = InputArrayStream(bytes_)
    stream.open_chunk(MARKER, FILE_VERSION)
    stream.read_uint32()
    if stream.check_valid_chunk("TriangleMeshf"):
        return "TriangleList"
    if stream.check_valid_chunk("PointCloudf"):
        return "PointList"
    if stream.check_valid_chunk("Polyline"):
        return "Curve"
    raise ValueError("invalid stream format.")


def read_triangle_mesh_entities(bytes_: bytes) -> List[TriangleMeshEntity]:
    stream = InputArrayStream(bytes_)
    stream.open_chunk(MARKER, FILE_VERSION)

    entities: List[TriangleMeshEntity] = []

    object_count = stream.read_uint32()
    for i in range(object_count):
        entity = read_triangle_mesh_entity(stream)
        entities.append(entity)

    return entities


def read_point_cloud_entities(bytes_: bytes) -> List[PointCloudEntity]:
    stream = InputArrayStream(bytes_)
    stream.open_chunk(MARKER, FILE_VERSION)

    entities: List[PointCloudEntity] = []

    object_count = stream.read_uint32()
    for i in range(object_count):
        entity = read_point_cloud_entity(stream)
        entities.append(entity)

    return entities


def read_polyline_entities(bytes_: bytes) -> List[PolylineEntity]:
    stream = InputArrayStream(bytes_)
    stream.open_chunk(MARKER, FILE_VERSION)

    entities: List[PolylineEntity] = []

    object_count = stream.read_uint32()
    for i in range(object_count):
        entity = read_polyline_entity(stream)
        entities.append(entity)

    return entities
