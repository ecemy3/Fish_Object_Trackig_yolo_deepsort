from ultralytics import YOLO
from pathlib import Path
import yaml
import time
import torch

def check_device():
    """
    GPU/CPU kontrolü yapar ve uygun device'ı döndürür
    """
    try:
        if torch.cuda.is_available():
            # CUDA destekli Torch varsa GPU kullan
            device = 'cuda'
            print(f"🚀 GPU kullanılacak: {torch.cuda.get_device_name(0)}")
            print(f"   CUDA Version: {torch.version.cuda}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            device = 'cpu'
            print("💻 CUDA destekli Torch bulunamadı, CPU kullanılacak")
            print("   Not: Eğitim GPU'ya göre daha yavaş olacak")
    except Exception as e:
        device = 'cpu'
        print(f"💻 CUDA destekli Torch bulunamadı, CPU kullanılacak. Hata: {e}")
        print("   Not: Eğitim GPU'ya göre daha yavaş olacak")
    return device

def train_yolov8(data_yaml_path):
    """
    YOLOv8m modelini 25 epoch boyunca eğitir ve detaylı loss/val değerlerini gösterir
    """
    print("\n" + "="*60)
    print(" FISH DETECTION - YOLOv8 EĞİTİMİ BAŞLIYOR conda ")
    print("="*60)
    
    # Data.yaml dosyasını kontrol et
    if not Path(data_yaml_path).exists():
        raise FileNotFoundError(f"Data.yaml dosyası bulunamadı: {data_yaml_path}")
    
    # Device kontrolü
    device = check_device()
    
    # YOLOv8 medium modelini yükle
    print(" YOLOv8m modeli yükleniyor...")
    model = YOLO('yolov8m.pt')
    
    # Eğitim parametreleri
    print("\n EĞİTİM PARAMETRELERİ:")
    print(f"    Model: YOLOv8m")
    print(f"    Epochs: 25")
    print(f"    Device: {device}")
    print(f"    Data: {data_yaml_path}")
    print(f"    Batch size: Auto")
    print(f"    Image size: 640x640")
    print(f"    Save dir: runs/detect/fish_detection")
    
    # Data.yaml içeriğini göster
    with open(data_yaml_path, 'r') as f:
        data_config = yaml.safe_load(f)
    
    print(f"\n DATASET BİLGİLERİ:")
    print(f"    Train: {data_config.get('train', 'N/A')}")
    print(f"    Valid: {data_config.get('val', 'N/A')}")
    print(f"    Test: {data_config.get('test', 'N/A')}")
    print(f"    Classes: {data_config.get('nc', 'N/A')} - {data_config.get('names', 'N/A')}")
    
    print("\n" + "="*60)
    print(" EĞİTİM BAŞLIYOR... (Bu işlem uzun sürebilir)")
    print("="*60)
    
    start_time = time.time()
    
    # Modeli eğit
    results = model.train(
        data=str(data_yaml_path),
        epochs=25,
        imgsz=640,
        batch=-1,  # Auto batch size
        device=device,  # GPU veya CPU
        verbose=True,
        plots=True,
        save=True,
        project='runs/detect',
        name='fish_detection',
        exist_ok=True,  # Aynı isimde klasör varsa üzerine yaz
        save_period=5,  # Her 5 epoch'ta bir kaydet
        val=True,  # Validation yap
        patience=10,  # Early stopping patience
        optimizer='AdamW',  # Optimizer
        lr0=0.01,  # Initial learning rate
        lrf=0.01,  # Final learning rate
        momentum=0.937,  # Momentum
        weight_decay=0.0005,  # Weight decay
        warmup_epochs=3,  # Warmup epochs
        warmup_momentum=0.8,  # Warmup momentum
        warmup_bias_lr=0.1,  # Warmup bias learning rate
        dropout=0.0,  # Dropout
        degrees=0.0,  # Rotation degrees
        translate=0.1,  # Translation
        scale=0.5,  # Scale
        shear=0.0,  # Shear
        perspective=0.0,  # Perspective
        flipud=0.0,  # Flip up-down
        fliplr=0.5,  # Flip left-right
        mosaic=1.0,  # Mosaic
        mixup=0.0,  # Mixup
        copy_paste=0.0,  # Copy-paste
    )
    
    end_time = time.time()
    training_time = end_time - start_time
    
    print("\n" + "="*60)
    print(" EĞİTİM TAMAMLANDI!")
    print("="*60)
    
    # Eğitim süresi
    hours = int(training_time // 3600)
    minutes = int((training_time % 3600) // 60)
    seconds = int(training_time % 60)
    print(f"  Toplam eğitim süresi: {hours:02d}:{minutes:02d}:{seconds:02d}")
    
    # Model dosyalarının yerini göster
    runs_dir = Path('runs/detect/fish_detection')
    weights_dir = runs_dir / 'weights'
    
    print(f"\n ÇIKTI DOSYALARI:")
    if weights_dir.exists():
        best_model = weights_dir / 'best.pt'
        last_model = weights_dir / 'last.pt'
        
        if best_model.exists():
            print(f"   En iyi model: {best_model.absolute()}")
        if last_model.exists():
            print(f"   Son model: {last_model.absolute()}")
    
    # Eğitim grafikleri
    results_png = runs_dir / 'results.png'
    if results_png.exists():
        print(f"  Eğitim grafikleri: {results_png.absolute()}")
    
    # Confusion matrix
    confusion_matrix = runs_dir / 'confusion_matrix.png'
    if confusion_matrix.exists():
        print(f"   Confusion Matrix: {confusion_matrix.absolute()}")
    
    # Validation sonuçları
    val_batch_labels = runs_dir / 'val_batch0_labels.jpg'
    val_batch_pred = runs_dir / 'val_batch0_pred.jpg'
    if val_batch_labels.exists():
        print(f"    Validation Labels: {val_batch_labels.absolute()}")
    if val_batch_pred.exists():
        print(f"   Validation Predictions: {val_batch_pred.absolute()}")
    
    print("\n" + "="*60)
    print(" TÜM İŞLEMLER BAŞARIYLA TAMAMLANDI!")
    print(" Detaylı sonuçlar için runs/detect/fish_detection klasörünü kontrol edin.")
    print("="*60)
    
    return results

def main():
    """
    Ana fonksiyon: Modeli eğit
    """
    try:
        # Merged dataset'in data.yaml dosyasını kontrol et
        data_yaml_path = Path("D:/Erkba/Fish_Object_Trackig/merged_fish_dataset/data.yaml")
        
        if not data_yaml_path.exists():
            print(" HATA: Birleştirilmiş dataset bulunamadı!")
            print(" Önce merge_datasets.py scriptini çalıştırın.")
            return
        
        # Modeli eğit
        results = train_yolov8(data_yaml_path)
        
    except Exception as e:
        print(f" HATA: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
