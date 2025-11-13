"""
Script để tải Grounding DINO model về local
Chạy script này trên máy CÓ INTERNET trước khi chuyển sang môi trường offline
"""

import os
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

def download_grounding_dino():
    """
    Tải Grounding DINO model từ HuggingFace về thư mục local
    """
    print("Bắt đầu tải Grounding DINO model...")
    
    # Tạo thư mục lưu model
    local_model_path = "./models/grounding-dino-tiny"
    os.makedirs(local_model_path, exist_ok=True)
    
    # Model ID trên HuggingFace
    model_id = "IDEA-Research/grounding-dino-tiny"
    
    try:
        # Tải processor (tokenizer + image processor)
        print(f"Đang tải processor từ {model_id}...")
        processor = AutoProcessor.from_pretrained(model_id)
        processor.save_pretrained(local_model_path)
        print(f"✓ Đã lưu processor vào {local_model_path}")
        
        # Tải model
        print(f"Đang tải model từ {model_id}...")
        model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id)
        model.save_pretrained(local_model_path)
        print(f"✓ Đã lưu model vào {local_model_path}")
        
        print("\n✓ Hoàn tất! Model đã được tải về local.")
        print(f"  Đường dẫn: {os.path.abspath(local_model_path)}")
        print("\nBạn có thể copy thư mục 'models' sang máy offline để sử dụng.")
        
    except Exception as e:
        print(f"\n✗ Lỗi khi tải model: {e}")
        print("Vui lòng kiểm tra kết nối internet và thử lại.")

def verify_offline_loading():
    """
    Kiểm tra xem model có thể load offline không
    """
    print("\n" + "="*50)
    print("Kiểm tra khả năng load offline...")
    print("="*50)
    
    local_model_path = "./models/grounding-dino-tiny"
    
    if not os.path.exists(local_model_path):
        print(f"✗ Không tìm thấy thư mục {local_model_path}")
        return False
    
    try:
        print("Đang load processor từ local...")
        processor = AutoProcessor.from_pretrained(
            local_model_path,
            local_files_only=True
        )
        print("✓ Load processor thành công")
        
        print("Đang load model từ local...")
        model = AutoModelForZeroShotObjectDetection.from_pretrained(
            local_model_path,
            local_files_only=True
        )
        print("✓ Load model thành công")
        
        print("\n✓ Kiểm tra thành công! Model có thể chạy offline.")
        return True
        
    except Exception as e:
        print(f"\n✗ Lỗi khi load offline: {e}")
        return False

if __name__ == "__main__":
    print("="*50)
    print("SCRIPT TẢI MODELS CHO MÔI TRƯỜNG OFFLINE")
    print("="*50)
    print()
    
    # Bước 1: Tải models
    download_grounding_dino()
    
    # Bước 2: Kiểm tra
    verify_offline_loading()
    
    print("\n" + "="*50)
    print("CẤU TRÚC THƯ MỤC SAU KHI TẢI:")
    print("="*50)
    print("""
    your_project/
    ├── models/
    │   └── grounding-dino-tiny/
    │       ├── config.json
    │       ├── preprocessor_config.json
    │       ├── tokenizer_config.json
    │       ├── model.safetensors
    │       └── ... (các file khác)
    ├── checkpoints/
    │   └── sam2.1_hiera_large.pt
    ├── configs/
    │   └── sam2.1/
    │       └── sam2.1_hiera_l.yaml
    └── main.py (script chính đã sửa)
    """)