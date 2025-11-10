import numpy as np
import matplotlib.pyplot as plt

# npz 파일 로드
npz = np.load('/home/aisec/junseo/lab/page_turner/demo_piece/BachJS__BWV830__BWV-830-2_synth.npz', allow_pickle=True)
sheets = npz['sheets']  # shape: (n_pages, H, W)

# 시각화
for i, page in enumerate(sheets):
    plt.figure(figsize=(10, 12))
    plt.imshow(page, cmap='gray', vmin=0, vmax=255)
    plt.title(f"Page {i+1}")
    plt.axis('off')
    plt.show()
