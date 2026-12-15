from typing import Optional, List
from . import ctm
from .input_array_stream import InputArrayStream
from .const import CUR_MEDIT_MESH_FILE_VERSION, MEDIT_MESH_FILE_IDENFIER, MeditMeshFileLabel
from .type import ArrayType, Geometry, TriangleMeshEntity, Image

def read_shell_geometry(stream: InputArrayStream) -> Geometry:
    vertices = ()
    faces = ()
    vcolors: Optional[bytes] = None
    vuvs: Optional[tuple[float, ...]] = None
    fuvs: Optional[tuple[float, ...]] = None
    ftexture_indices: Optional[tuple[int, ...]] = None

    while not stream.eof():
        label = stream.read_uint32()
        if label == MeditMeshFileLabel.shellGeometryEnd.value:
            break

        if label == MeditMeshFileLabel.shellVertices.value:
            stream.open_chunk()
            vertices = stream.read_vector_legacy(ArrayType.Float32Array, 3)
            stream.close_chunk()
        elif label == MeditMeshFileLabel.shellPolygons.value:
            stream.open_chunk()
            faces = stream.read_vector_legacy(ArrayType.Uint32Array, 3)
            stream.close_chunk()
        elif label == MeditMeshFileLabel.shellVertexColors.value:
            stream.open_chunk()
            fcolors = stream.read_vector_legacy(ArrayType.Float32Array, 3)
            icolors = bytearray(len(fcolors) * 3)
            for i in range(len(fcolors)):
                icolors[i] = round(fcolors[i] * 255)
            vcolors = bytes(icolors)
            stream.close_chunk()
        elif label == MeditMeshFileLabel.shellTCoordinatePerPoint.value:
            stream.open_chunk()
            vuvs = stream.read_vector_legacy(ArrayType.Float32Array, 2)
            stream.close_chunk()
        elif label == MeditMeshFileLabel.shellTCoordinatePerTriangle.value:
            stream.open_chunk()
            fuvs = stream.read_vector_legacy(ArrayType.Float32Array, 6)
            stream.close_chunk()
        elif label == MeditMeshFileLabel.shellTextureIndices.value:
            stream.open_chunk()
            ftexture_indices = stream.read_vector_legacy(ArrayType.Uint32Array, 1)
            stream.close_chunk()
        else:
            stream.skip_chunk()

    return {
        "vertices": vertices,
        "faces": faces,
        "vcolors": vcolors,
        "vuvs": vuvs,
        "fuvs": fuvs,
        "ftextureIndices": ftexture_indices,
    }


def read_medit_mesh_file_shell(stream: InputArrayStream) -> TriangleMeshEntity:
    this_function_version = 2

    name: str = ""
    matrix = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    geometry: Optional[Geometry] = None
    textures: Optional[list[Image]] = None

    while not stream.eof():
        label = stream.read_uint32()
        if label == MeditMeshFileLabel.shellEnd.value:
            break

        if label == MeditMeshFileLabel.shellVersion.value:
            version = stream.read_uint32()
            if version > this_function_version:
                raise ValueError(f"Unsupported medit mesh info version: {version}")
        elif label == MeditMeshFileLabel.shellNameLegacy.value:
            name = stream.read_u16_string()
        elif label == MeditMeshFileLabel.shellName.value:
            stream.open_chunk()
            name = stream.read_u16_string()
            stream.close_chunk()
        elif label == MeditMeshFileLabel.shellMatrix.value:
            matrix = stream.read_float64_array(16)
        elif label == MeditMeshFileLabel.shellGeometryCTM.value:
            geometry = ctm.read_geometry(stream)
        elif label == MeditMeshFileLabel.shellGeometry.value:
            stream.open_chunk()
            geometry = read_shell_geometry(stream)
            stream.close_chunk()
        elif label == MeditMeshFileLabel.shellTextureJpeg.value:
            if textures is None:
                textures = []
            texture = stream.read_jpeg()
            textures.append(texture)
        # todo: support scan materials
        # case MeditMeshFileLabel.shellTeethFlags:
        # case MeditMeshFileLabel.shellMetalFlags:
        # case MeditMeshFileLabel.shellCariesFlags:
        else:
            stream.skip_chunk()

    if geometry is None:
        raise ValueError("Invalid medit mesh info shell: missing geometry")

    return {
        "name": name,
        "vertices": geometry["vertices"],
        "faces": geometry["faces"],
        "vcolors": geometry.get("vcolors"),
        "vuvs": geometry.get("vuvs"),
        "fuvs": geometry.get("fuvs"),
        "ftextureIndices": geometry.get("ftextureIndices"),
        "textures": textures,
        "xform": matrix,
    }


def read_medit_mesh_file_shell_legacy(stream: InputArrayStream) -> TriangleMeshEntity:
    name: str = ""
    matrix = (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    vertices = ()
    faces = ()
    vcolors: Optional[bytes] = None
    vuvs: Optional[tuple[float, ...]] = None
    fuvs: Optional[tuple[float, ...]] = None
    textures: Optional[list[Image]] = None

    while not stream.eof():
        label = stream.read_uint32()
        if label == MeditMeshFileLabel.shellEnd.value:
            break

        if label == MeditMeshFileLabel.shellVersion.value:
            stream.read_uint32()
        elif label == MeditMeshFileLabel.shellName.value:
            name = stream.read_u16_string()
        elif label == MeditMeshFileLabel.shellMatrix.value:
            matrix = stream.read_float64_array(16)
        elif label == MeditMeshFileLabel.shellVertices.value:
            vertices = stream.read_vector_legacy(ArrayType.Float32Array, 3)
        elif label == MeditMeshFileLabel.shellPolygons.value:
            faces = stream.read_vector_legacy(ArrayType.Uint32Array, 3)
        elif label == MeditMeshFileLabel.shellVertexColors.value:
            fcolors = stream.read_vector_legacy(ArrayType.Float32Array, 3)
            icolors = bytearray(len(fcolors) * 3)
            for i in range(len(fcolors)):
                icolors[i] = round(fcolors[i] * 255)
            vcolors = bytes(icolors)
        elif label == MeditMeshFileLabel.shellTextureJpeg.value:
            if textures is None:
                textures = []
            texture = stream.read_jpeg()
            textures.append(texture)
        elif label == MeditMeshFileLabel.shellTCoordinatePerPoint.value:
            vuvs = stream.read_vector_legacy(ArrayType.Float32Array, 2)
        elif label == MeditMeshFileLabel.shellTCoordinatePerTriangle.value:
            fuvs = stream.read_vector_legacy(ArrayType.Float32Array, 6)
        else:
            raise ValueError(f"Invalid medit mesh info shell label: {label}")

    return {
        "name": name,
        "vertices": vertices,
        "faces": faces,
        "vcolors": vcolors,
        "vuvs": vuvs,
        "fuvs": fuvs,
        "textures": textures,
        "xform": matrix,
    }


def read_medit_mesh_info(stream: InputArrayStream):
    this_function_version = 3

    medit_mesh_info_version = 0
    entity: Optional[TriangleMeshEntity] = None

    while not stream.eof():
        label = stream.read_uint32()
        if label == MeditMeshFileLabel.meshInfoEnd.value:
            break

        if label == MeditMeshFileLabel.meshInfoVersion.value:
            medit_mesh_info_version = stream.read_uint32()
            if medit_mesh_info_version > this_function_version:
                raise ValueError(f"Unsupported medit mesh info version: {medit_mesh_info_version}")
        elif label in (MeditMeshFileLabel.meshInfoPreferredNeutralFormat.value, MeditMeshFileLabel.meshInfoAligned.value):
            stream.read_uint32()
        elif label == MeditMeshFileLabel.meshInfoShell.value:
            v = stream.read_uint32()
            if v != MeditMeshFileLabel.shellStart.value:
                raise ValueError(f"Invalid medit mesh info shell label: {v}")

            entity = read_medit_mesh_file_shell(stream) if medit_mesh_info_version >= 2 else read_medit_mesh_file_shell_legacy(stream)
        else:
            stream.skip_chunk()

    return entity


def check_medit_mesh_file_validity_and_version(stream: InputArrayStream) -> int:
    if stream.read_uint32() != MeditMeshFileLabel.fileIdentifer.value:
        raise ValueError("Invalid medit mesh file format.")

    if stream.read_u16_string() != MEDIT_MESH_FILE_IDENFIER:
        raise ValueError("Invalid medit mesh file format.")

    if stream.read_uint32() != MeditMeshFileLabel.fileVersion.value:
        raise ValueError("Invalid medit mesh file format.")

    file_version = stream.read_uint32()
    if file_version > CUR_MEDIT_MESH_FILE_VERSION:
        raise ValueError(f"Unsupported medit mesh file version: {file_version}")

    return file_version


def read_triangle_mesh_entities(bytes_buffer: bytes) -> List[TriangleMeshEntity]:
    stream = InputArrayStream(bytes_buffer)

    entities: List[TriangleMeshEntity] = []

    file_version = check_medit_mesh_file_validity_and_version(stream)

    while not stream.eof():
        label = stream.read_uint32()
        if label == MeditMeshFileLabel.fileEnd.value:
            break

        if label == MeditMeshFileLabel.filePreviewImage.value:
            stream.read_vector_legacy(ArrayType.Uint8Array, 1)
        elif label == MeditMeshFileLabel.baseProgress.value:
            stream.read_uint32()
        elif label == MeditMeshFileLabel.meshInfoStart.value:
            entity = read_medit_mesh_info(stream)
            if entity:
                entities.append(entity)
        else:
            if file_version >= 3:
                stream.skip_chunk()

    return entities
