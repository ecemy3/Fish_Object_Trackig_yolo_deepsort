import os
import shutil
import yaml
from pathlib import Path

def create_merged_dataset():
    """
    3 farklı YOLO8 formatındaki dataset'i birleştirip yeni bir dataset oluşturur
    """
    
    # Ana dizin
    base_dir = Path("D:/Erkba/Fish_Object_Trackig")
    
    # Dataset dizinleri
    dataset_dirs = [
        base_dir / "Fish Object Tracking.v1i.yolov8",
        base_dir / "fish.v2i.yolov8", 
        base_dir / "LAHATAN---.v1-fish.yolov8"
    ]
    
    # Yeni birleştirilmiş dataset dizini
    merged_dir = base_dir / "merged_fish_dataset"
    
    # Eski dataset varsa sil
    if merged_dir.exists():
        print(f"Eski dataset siliniyor: {merged_dir}")
        shutil.rmtree(merged_dir)
    
    # Dizinleri oluştur
    for split in ['train', 'valid', 'test']:
        (merged_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (merged_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    print("Dataset'ler birleştiriliyor...")
    
    # Her dataset için dosyaları kopyala
    for dataset_idx, dataset_dir in enumerate(dataset_dirs):
        print(f"\nDataset {dataset_idx + 1}: {dataset_dir.name}")
        
        for split in ['train', 'valid', 'test']:
            images_dir = dataset_dir / split / 'images'
            labels_dir = dataset_dir / split / 'labels'
            
            if images_dir.exists():
                image_files = list(images_dir.glob('*.jpg'))
                print(f"  {split}: {len(image_files)} resim")
                
                for img_file in image_files:
                    # Benzersiz isim oluştur
                    new_name = f"dataset{dataset_idx + 1}_{img_file.name}"
                    
                    # Resmi kopyala
                    shutil.copy2(img_file, merged_dir / split / 'images' / new_name)
                    
                    # Label dosyasını kopyala (varsa)
                    label_file = labels_dir / (img_file.stem + '.txt')
                    if label_file.exists():
                        new_label_name = f"dataset{dataset_idx + 1}_{img_file.stem}.txt"
                        shutil.copy2(label_file, merged_dir / split / 'labels' / new_label_name)
    
    # data.yaml dosyası oluştur
    data_yaml = {
        'train': str(merged_dir / 'train' / 'images'),
        'val': str(merged_dir / 'valid' / 'images'), 
        'test': str(merged_dir / 'test' / 'images'),
        'nc': 1,
        'names': ['Fish']
    }
    
    with open(merged_dir / 'data.yaml', 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"\nBirleştirilmiş dataset oluşturuldu: {merged_dir}")
    
    # Dosya sayılarını kontrol et
    total_images = 0
    total_labels = 0
    
    print("\n" + "="*50)
    print("DATASET ÖZET BİLGİLERİ")
    print("="*50)
    
    for split in ['train', 'valid', 'test']:
        img_count = len(list((merged_dir / split / 'images').glob('*.jpg')))
        label_count = len(list((merged_dir / split / 'labels').glob('*.txt')))
        total_images += img_count
        total_labels += label_count
        print(f"{split.upper()}: {img_count} resim, {label_count} label")
    
    print(f"\nTOPLAM: {total_images} resim, {total_labels} label")
    print(f"Data YAML dosyası: {merged_dir / 'data.yaml'}")
    print("="*50)
    
    return merged_dir / 'data.yaml'

def main():
    """
    Ana fonksiyon: Dataset'leri birleştir
    """
    try:
        print("FISH DATASET BİRLEŞTİRME İŞLEMİ")
        print("="*50)
        
        # Dataset'leri birleştir
        data_yaml_path = create_merged_dataset()
        
        print(f"\n İŞLEM BAŞARIYLA TAMAMLANDI!")
        print(f" Birleştirilmiş dataset: {data_yaml_path.parent}")
        print(f" Yapılandırma dosyası: {data_yaml_path}")
        print("\n Artık train_model.py ile eğitime başlayabilirsiniz!")
        
    except Exception as e:
        print(f" HATA: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
