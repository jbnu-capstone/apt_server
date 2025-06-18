import numpy as np
from PIL import Image
from pathlib import Path
from pdf2image import convert_from_path, convert_from_bytes
from io import BytesIO

def convert_binary_to_npz(binary_data, target_size=(1181, 835)):
    """
    PDF 또는 이미지 바이너리 데이터를 받아서 grayscale + 리사이즈 후 .npz 파일 생성
    모든 페이지를 처리하여 sheets 배열은 (N, H, W) 형태
    """
    
    # 바이너리 데이터에서 파일 타입 추정 (PDF 매직 넘버 확인)
    is_pdf = binary_data.startswith(b'%PDF')
    
    # PDF → 이미지 리스트 or 단일 이미지 열기
    if is_pdf:
        images = convert_from_bytes(binary_data, dpi=200)
    else:
        # 이미지 파일인 경우
        img_buffer = BytesIO(binary_data)
        images = [Image.open(img_buffer)]

    processed_images = []
    orig_sizes = [] 
    
    for img in images:
        orig_sizes.append(img.size)

        gray = img.convert("L")
        resized = gray.resize(target_size[::-1], Image.LANCZOS)
        processed_images.append(np.array(resized))

    # (N, H, W) 형태로 변환
    sheets_array = np.stack(processed_images, axis=0)

    # 빈 필드 정의
    empty = np.array([])

    return {
        'sheets': sheets_array,
        'coords': empty,
        'bars': empty,
        'systems': empty,
        'synthesized': True
    }, orig_sizes

    # # 저장
    # np.savez(output_path,
    #          sheets=sheets_array,
    #          coords=empty,
    #          bars=empty,
    #          systems=empty,
    #          synthesized=True)
    #
    # print(f"[완료] 저장됨: {output_path}, shape: {sheets_array.shape}")

def convert_to_npz(input_path, target_size=(1181, 835)):
    """
    PDF 또는 이미지 파일을 받아서 grayscale + 리사이즈 후 .npz 파일 생성
    모든 페이지를 처리하여 sheets 배열은 (N, H, W) 형태
    """
    input_path = Path(input_path)
    assert input_path.exists(), f"파일 없음: {input_path}"

    # PDF → 이미지 리스트 or 단일 이미지 열기
    if input_path.suffix.lower() == '.pdf':
        images = convert_from_path(str(input_path), dpi=200)
    else:
        images = [Image.open(str(input_path))]

    processed_images = []
    orig_sizes = [] 
    
    for img in images:
        orig_sizes.append(img.size)

        gray = img.convert("L")
        resized = gray.resize(target_size[::-1], Image.LANCZOS)
        processed_images.append(np.array(resized))

    # (N, H, W) 형태로 변환
    sheets_array = np.stack(processed_images, axis=0)

    # 빈 필드 정의
    empty = np.array([])

    return {
        'sheets': sheets_array,
        'coords': empty,
        'bars': empty,
        'systems': empty,
        'synthesized': True
    }, orig_sizes

    # # 저장
    # np.savez(output_path,
    #          sheets=sheets_array,
    #          coords=empty,
    #          bars=empty,
    #          systems=empty,
    #          synthesized=True)
    #
    # print(f"[완료] 저장됨: {output_path}, shape: {sheets_array.shape}")


if __name__ == '__main__':
    data = convert_to_npz('/home/aisec/junseo/lab/page_turner/fur_elise_split.pdf')
