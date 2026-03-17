import os
# PyTorch güvenlik ayarlarını devre dışı bırak
os.environ['TORCH_SERIALIZATION_SAFE_GLOBALS'] = 'True'
os.environ['PYTORCH_ENABLE_MPS_FALLBACK'] = '1'

from ultralytics import YOLO
import cv2
from pathlib import Path
import yaml
import glob
import warnings
import torch

# PyTorch'un weights_only ayarını patch et
original_load = torch.load
def patched_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return original_load(*args, **kwargs)
torch.load = patched_load

# Uyarıları sustur
warnings.filterwarnings('ignore')
os.environ['YOLO_VERBOSE'] = 'False'

class FishTracking:
    def __init__(self):
        # Projenin ana dizinini al
        self.base_dir = os.path.dirname(os.path.abspath(__file__))
        
        # En iyi eğitilmiş model dosyasının yolunu belirle
        self.weights_path = os.path.join(self.base_dir, 'runs', 'detect', 'fish_detection', 'weights', 'best.pt')
        
        # Otomatik video dosyası bulma
        self.video_path = self._find_video_file()
        
        # ByteTrack yapılandırma dosyasının yolunu belirle
        self.bytetrack_yaml_path = os.path.join(self.base_dir, 'configs', 'bytetrack.yaml')
        
        # Çıktı dizinini oluştur
        self.output_dir = os.path.join(self.base_dir, 'tracking_results')
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Model yükleme
        self.model = self._load_model_simple()
        
        if self.model is None:
            print("[HATA] Hicbir model yuklenemedi!")
            return
        
        # ByteTrack yapılandırmasını oluştur
        self._create_bytetrack_config()
    
    def _load_model_simple(self):
        """Sadece best.pt modelini yükle"""
        print("[BILGI] Model yukleme basliyor...")
        
        # Environment variables ayarla
        os.environ['TORCH_SERIALIZATION_SAFE_GLOBALS'] = 'True'
        
        # Önce best.pt'nin varlığını kontrol et
        if not os.path.exists(self.weights_path):
            print(f"[HATA] best.pt dosyasi bulunamadi: {self.weights_path}")
            print("[BILGI] Lutfen egitilmis best.pt modelini runs/detect/fish_detection/weights/ klasorune koyun")
            return None
        
        try:
            print(f"[BILGI] Egitilmis model yukleniyor: {self.weights_path}")
            
            # PyTorch load fonksiyonunu güvenli hale getir
            import torch
            original_load = torch.load
            def safe_load(*args, **kwargs):
                kwargs['weights_only'] = False
                kwargs['map_location'] = 'cpu'  # CPU'ya zorla
                return original_load(*args, **kwargs)
            torch.load = safe_load
            
            # Model yükle
            model = YOLO(self.weights_path)
            
            # Torch load'u eski haline çevir
            torch.load = original_load
            
            print("[OK] Egitilmis model basariyla yuklendi!")
            return model
            
        except Exception as e:
            print(f"[HATA] Model yuklenemedi: {str(e)}")
            print("[BILGI] PyTorch uyumluluk sorunu olabilir")
            return None
    
    def _find_video_file(self):
        """Videos klasöründe mevcut video dosyalarını bulur"""
        videos_dir = os.path.join(self.base_dir, 'videos')
        
        # Desteklenen video formatları
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']
        
        for ext in video_extensions:
            video_files = glob.glob(os.path.join(videos_dir, ext))
            if video_files:
                # İlk bulunan video dosyasını döndür
                return video_files[0]
        
        # Varsayılan dosya adı
        return os.path.join(videos_dir, 'fish_video.mp4')
        
    def _create_bytetrack_config(self):
        """ByteTrack yapılandırma dosyasını oluşturur"""
        config_dir = os.path.join(self.base_dir, 'configs')
        os.makedirs(config_dir, exist_ok=True)
        
        # ByteTrack parametreleri (fish tracking için optimize edilmiş)
        bytetrack_config = {
            'tracker_type': 'bytetrack',
            'track_high_thresh': 0.5,      # Yüksek güven eşiği
            'track_low_thresh': 0.1,       # Düşük güven eşiği  
            'new_track_thresh': 0.6,       # Yeni track oluşturma eşiği
            'track_buffer': 30,            # Track buffer (balık hızına göre ayarlandı)
            'match_thresh': 0.8,           # Eşleştirme eşiği
            'min_box_area': 10,            # Minimum bounding box alanı
            'fuse_score': True,            # confidence score ile iou mesafesini birlestir
            'mot20': False                 # MOT20 formatı kullanılmayacak
        }
        
        with open(self.bytetrack_yaml_path, 'w') as f:
            yaml.dump(bytetrack_config, f, default_flow_style=False)
        
        print(f"[OK] ByteTrack yapilandirmasi olusturuldu: {self.bytetrack_yaml_path}")

    def detect_fish(self):
        """Fish detection yapar ve sonuçları döndürür"""
        if not os.path.exists(self.video_path):
            print(f"[HATA] Video dosyasi bulunamadi: {self.video_path}")
            print("[BILGI] Lutfen 'videos' klasorune video dosyanizi koyun.")
            self._list_available_videos()
            return None
            
        print(f"[BILGI] Fish detection basliyor...")
        print(f"[BILGI] Video: {os.path.basename(self.video_path)}")
        
        try:
            # Detection yap (stream=True ile memory optimizasyonu)
            results = self.model.predict(
                source=self.video_path, 
                show=False,                 # GUI kapalı (OpenCV hatası için)
                line_width=2,
                save=True,
                project=self.output_dir,
                name='fish_detection',
                exist_ok=True,
                stream=True,                # Memory optimization
                verbose=False               # Daha az çıktı
            )
            
            # Results'ı işle
            frame_count = 0
            total_detections = 0
            
            for result in results:
                frame_count += 1
                if result.boxes is not None:
                    total_detections += len(result.boxes)
                
                # Her 100 frame'de bir bilgi ver
                if frame_count % 100 == 0:
                    print(f"[BILGI] Frame {frame_count} islendi...")
            
            print(f"[OK] Detection tamamlandi!")
            print(f"[BILGI] Toplam frame: {frame_count}")
            print(f"[BILGI] Toplam tespit: {total_detections}")
            print(f"[BILGI] Sonuclar: {os.path.join(self.output_dir, 'fish_detection')}")
            
            return results
            
        except Exception as e:
            print(f"[HATA] Detection sirasinda hata: {e}")
            return None

    def track_fish(self):
        """Fish tracking yapar (ByteTrack algoritması ile)"""
        if not os.path.exists(self.video_path):
            print(f"[HATA] Video dosyasi bulunamadi: {self.video_path}")
            print("[BILGI] Lutfen 'videos' klasorune video dosyanizi koyun.")
            self._list_available_videos()
            return None
            
        print(f"[BILGI] Fish tracking basliyor...")
        print(f"[BILGI] Video: {os.path.basename(self.video_path)}")
        print(f"[BILGI] Tracker: ByteTrack")
        
        try:
            # Tracking yap (stream=True ile memory optimizasyonu)
            results = self.model.track(
                source=self.video_path,
                persist=True,                           # Track ID'leri koru
                tracker=self.bytetrack_yaml_path,       # ByteTrack yapılandırması
                show=False,                             # GUI kapalı (OpenCV hatası için)
                line_width=2,                           # Çizgi kalınlığı
                save=True,                              # Video kaydet
                project=self.output_dir,                # Proje dizini
                name='fish_tracking',                   # Alt dizin adı
                exist_ok=True,                          # Var olan dizini üzerine yaz
                stream=True,                            # Memory optimization
                verbose=False                           # Daha az çıktı
            )
            
            # Results'ı işle
            frame_count = 0
            total_detections = 0
            unique_tracks = set()
            
            for result in results:
                frame_count += 1
                if result.boxes is not None:
                    total_detections += len(result.boxes)
                    if result.boxes.id is not None:
                        track_ids = result.boxes.id.cpu().numpy()
                        unique_tracks.update(track_ids)
                
                # Her 100 frame'de bir bilgi ver
                if frame_count % 100 == 0:
                    print(f"[BILGI] Frame {frame_count} islendi...")
            
            print(f"[OK] Fish tracking tamamlandi!")
            print(f"[BILGI] Toplam frame: {frame_count}")
            print(f"[BILGI] Toplam tespit: {total_detections}")
            print(f"[BILGI] Benzersiz track: {len(unique_tracks)}")
            print(f"[BILGI] Sonuclar: {os.path.join(self.output_dir, 'fish_tracking')}")
            
            return results
            
        except Exception as e:
            print(f"[HATA] Tracking sirasinda hata: {e}")
            return None
    
    def _list_available_videos(self):
        """Mevcut video dosyalarını listeler"""
        videos_dir = os.path.join(self.base_dir, 'videos')
        video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']
        
        print("[BILGI] Mevcut video dosyalari:")
        video_found = False
        
        for ext in video_extensions:
            video_files = glob.glob(os.path.join(videos_dir, ext))
            for video_file in video_files:
                print(f"  - {os.path.basename(video_file)}")
                video_found = True
        
        if not video_found:
            print("  [BILGI] Hic video dosyasi bulunamadi.")
            print("  [BILGI] Lutfen videos/ klasorune bir video dosyasi koyun.")
    
    def change_video(self, video_name):
        """Video dosyasını değiştirir"""
        videos_dir = os.path.join(self.base_dir, 'videos')
        new_video_path = os.path.join(videos_dir, video_name)
        
        if os.path.exists(new_video_path):
            self.video_path = new_video_path
            print(f"[OK] Video degistirildi: {video_name}")
            return True
        else:
            print(f"[HATA] Video dosyasi bulunamadi: {video_name}")
            return False

    def track_fish_realtime(self):
        """Real-time fish tracking (video işleme, GUI olmadan)"""
        if not os.path.exists(self.video_path):
            print(f"[HATA] Video dosyasi bulunamadi: {self.video_path}")
            print("[BILGI] Lutfen 'videos' klasorune video dosyanizi koyun.")
            self._list_available_videos()
            return
            
        print(f"[BILGI] Real-time fish tracking basliyor...")
        print(f"[BILGI] Video: {os.path.basename(self.video_path)}")
        print(f"[BILGI] GUI destegi olmadigi icin sadece konsol ciktisi verilecek.")
        
        try:
            # Video yakalama
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                print("[HATA] Video dosyasi acilamadi!")
                return
                
            frame_count = 0
            total_detections = 0
            unique_tracks = set()
            
            # Video özelliklerini al
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            print(f"[BILGI] Video FPS: {fps:.1f}, Toplam frame: {total_frames}")
            print("[BILGI] Isleme basliyor... (ESC tusuna basin durdurma icin)")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame_count += 1
                
                # Tracking yap
                results = self.model.track(
                    source=frame,
                    persist=True,
                    tracker=self.bytetrack_yaml_path,
                    show=False,
                    verbose=False
                )
                
                # Sonuçları analiz et
                if results and len(results) > 0:
                    if results[0].boxes is not None:
                        current_detections = len(results[0].boxes)
                        total_detections += current_detections
                        
                        if results[0].boxes.id is not None:
                            track_ids = results[0].boxes.id.cpu().numpy()
                            unique_tracks.update(track_ids)
                            
                            # Konsol çıktısı (her 50 frame'de bir)
                            if frame_count % 50 == 0:
                                print(f"[BILGI] Frame {frame_count}/{total_frames} - "
                                      f"Mevcut tespit: {current_detections}, "
                                      f"Aktif track: {len(track_ids)}, "
                                      f"Toplam benzersiz track: {len(unique_tracks)}")
                
                # Progress güncelleme
                if frame_count % 100 == 0:
                    progress = (frame_count / total_frames) * 100
                    print(f"[BILGI] Ilerleme: {progress:.1f}% ({frame_count}/{total_frames})")
                
                # ESC tuşu kontrolü (OpenCV imshow olmadan)
                # Bu durumda sadece frame count'a göre durdurma
                
            cap.release()
            
            print(f"[OK] Real-time tracking tamamlandi!")
            print(f"[BILGI] Toplam frame: {frame_count}")
            print(f"[BILGI] Toplam tespit: {total_detections}")
            print(f"[BILGI] Benzersiz track: {len(unique_tracks)}")
            
        except Exception as e:
            print(f"[HATA] Real-time tracking sirasinda hata: {e}")
        except KeyboardInterrupt:
            print("\n[BILGI] Kullanici tarafindan durduruldu.")
            if 'cap' in locals():
                cap.release()

    def analyze_video(self):
        """Video dosyasını analiz eder"""
        if not os.path.exists(self.video_path):
            print(f"[HATA] Video dosyasi bulunamadi: {self.video_path}")
            self._list_available_videos()
            return
        
        print(f"[BILGI] Video analizi basliyor...")
        print(f"[BILGI] Video: {os.path.basename(self.video_path)}")
        
        cap = cv2.VideoCapture(self.video_path)
        
        if not cap.isOpened():
            print("[HATA] Video dosyasi acilamadi!")
            return
        
        # Video özelliklerini al
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        file_size = os.path.getsize(self.video_path) / (1024 * 1024)  # MB
        
        cap.release()
        
        print("[BILGI] Video Analiz Sonuclari:")
        print(f"  Dosya adi: {os.path.basename(self.video_path)}")
        print(f"  Dosya boyutu: {file_size:.1f} MB")
        print(f"  Cozunurluk: {width}x{height}")
        print(f"  FPS: {fps:.2f}")
        print(f"  Toplam frame: {total_frames}")
        print(f"  Sure: {duration:.2f} saniye ({duration/60:.1f} dakika)")
        
        # Tracking için uygunluk değerlendirmesi
        print("\n[BILGI] Tracking Uygunluk Degerlendirmesi:")
        
        if fps < 15:
            print("  [UYARI] Dusuk FPS - tracking performansi etkilenebilir")
        elif fps > 60:
            print("  [BILGI] Yuksek FPS - cok iyi tracking performansi beklenir")
        else:
            print("  [OK] Uygun FPS degeri")
        
        if width * height > 1920 * 1080:
            print("  [BILGI] Yuksek cozunurluk - detayли tracking ama yavas islem")
        elif width * height < 640 * 480:
            print("  [UYARI] Dusuk cozunurluk - kucuk nesneler kacabilir")
        else:
            print("  [OK] Uygun cozunurluk")
        
        if duration > 300:  # 5 dakika
            print("  [BILGI] Uzun video - islem suresi uzun olabilir")
        
        input("\nDevam etmek icin Enter tusuna basin...")

def create_sample_video_folder():
    """Örnek video klasörü oluşturur"""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    videos_dir = os.path.join(base_dir, 'videos')
    os.makedirs(videos_dir, exist_ok=True)
    
    print(f"[OK] Videos klasoru olusturuldu: {videos_dir}")

def show_video_menu(ft):
    """Video seçim menüsü"""
    videos_dir = os.path.join(ft.base_dir, 'videos')
    video_extensions = ['*.mp4', '*.avi', '*.mov', '*.mkv', '*.wmv', '*.flv']
    
    video_files = []
    for ext in video_extensions:
        video_files.extend(glob.glob(os.path.join(videos_dir, ext)))
    
    if not video_files:
        print("[BILGI] Hic video dosyasi bulunamadi.")
        return
    
    print("\nMevcut video dosyalari:")
    for i, video_file in enumerate(video_files, 1):
        current = " (Secili)" if video_file == ft.video_path else ""
        print(f"{i}. {os.path.basename(video_file)}{current}")
    
    try:
        choice = int(input(f"\nVideo secin (1-{len(video_files)}): ")) - 1
        if 0 <= choice < len(video_files):
            ft.video_path = video_files[choice]
            print(f"[OK] Video secildi: {os.path.basename(ft.video_path)}")
        else:
            print("[HATA] Gecersiz secim!")
    except ValueError:
        print("[HATA] Gecersiz giris!")

def main():
    """Ana fonksiyon: Kullanıcıya seçenekler sunar"""
    print("\n" + "="*60)
    print("FISH TRACKING SISTEMI - ByteTrack Algoritmasi")
    print("="*60)
    
    # Gerekli klasörleri oluştur
    create_sample_video_folder()
    
    # FishTracking sınıfını oluştur
    ft = FishTracking()
    
    if not hasattr(ft, 'model') or ft.model is None:
        print("[HATA] Model yuklenemedi. Program sonlandiriliyor.")
        return
    
    while True:
        current_video = os.path.basename(ft.video_path) if os.path.exists(ft.video_path) else "Yok"
        print(f"\nMevcut video: {current_video}")
        
        print("\nSecenekler:")
        print("1. Fish Detection (sadece tespit)")
        print("2. Fish Tracking (ByteTrack ile takip)")
        print("3. Real-time Tracking (canli takip)")
        print("4. Video Sec")
        print("5. Video Analizi")
        print("6. Cikis")
        
        try:
            choice = input("\nSeciminizi yapin (1-6): ").strip()
            
            if choice == '1':
                print("\n[BILGI] Fish Detection baslatiliyor...")
                ft.detect_fish()
                
            elif choice == '2':
                print("\n[BILGI] Fish Tracking baslatiliyor...")
                ft.track_fish()
                
            elif choice == '3':
                print("\n[BILGI] Real-time Tracking baslatiliyor...")
                ft.track_fish_realtime()
                
            elif choice == '4':
                show_video_menu(ft)
                
            elif choice == '5':
                ft.analyze_video()
                
            elif choice == '6':
                print("\n[BILGI] Cikis yapiliyor...")
                break
                
            else:
                print("[HATA] Gecersiz secim! Lutfen 1-6 arasi bir sayi girin.")
                
        except KeyboardInterrupt:
            print("\n\n[BILGI] Cikis yapiliyor...")
            break
        except Exception as e:
            print(f"[HATA] Hata: {e}")

if __name__ == "__main__":
    main()
