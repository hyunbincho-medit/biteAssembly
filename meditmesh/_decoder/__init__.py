"""meditMesh / celeb 디코더 (복사본).

출처: https://github.com/medit-platform/python-mesh-decoder
      커밋 40f43a0 (NO-JIRA 리팩토링), 패키지 mesh_decoder 0.1.0
복사일: 2026-12-15

원본과 다른 점:
- input_array_stream.py: jpeg4py를 파일 맨 위가 아니라 read_jpeg() 안에서 불러옵니다.
  텍스처가 없는 메쉬는 jpeg4py(와 시스템 라이브러리 libturbojpeg) 없이 읽을 수 있습니다.

원본이 갱신되면 이 폴더의 모듈을 다시 복사하고 위 변경을 다시 적용하세요.
"""
