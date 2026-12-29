# UTKFace Yüz Analizi

UTKFace veri kümesi üzerinde yüz görüntülerinin ön işlenmesi, yüz hizalama, klasik makine öğrenmesi ile yaş tahmini ve cinsiyet sınıflandırması, görüntü koşullarına dayanıklılık deneyleri ve Streamlit tabanlı demo uygulamasını bir araya getiren akademik proje.

> **Proje notu:** Bu çalışma eğitim ve araştırma amaçlıdır. Model çıktıları kimlik tespiti, işe alım, sağlık, güvenlik veya başka gerçek hayat kararlarında kullanılmamalıdır. Yüz görüntüleri kişisel veri niteliği taşıyabilir; yalnızca işleme izni bulunan görseller kullanılmalıdır.

## İçindekiler

- [Projenin amacı](#projenin-amacı)
- [Özellikler](#özellikler)
- [Kullanılan yöntemler](#kullanılan-yöntemler)
- [Depo yapısı](#depo-yapısı)
- [Gereksinimler](#gereksinimler)
- [Kurulum](#kurulum)
- [Veri kümesinin hazırlanması](#veri-kümesinin-hazırlanması)
- [Uygulamayı çalıştırma](#uygulamayı-çalıştırma)
- [Eğitim ve değerlendirme](#eğitim-ve-değerlendirme)
- [Deney sonuçları](#deney-sonuçları)
- [Sınırlamalar](#sınırlamalar)
- [Tekrarlanabilirlik ve raporlama](#tekrarlanabilirlik-ve-raporlama)
- [Katkı ve kaynaklar](#katkı-ve-kaynaklar)

## Projenin amacı

Projenin amacı, yüz görüntülerinden yaş tahmini ve cinsiyet sınıflandırması için klasik görüntü işleme ve makine öğrenmesi yöntemlerini incelemek; ön işleme ve hizalama adımlarının etkisini değerlendirmek; farklı görüntü koşullarında sistem davranışını gözlemlemek ve bu işlevleri bir arayüz üzerinden sunmaktır.

Çalışma iki ana bölümden oluşur:

1. **Veri hazırlama ve deney hattı:** UTKFace görüntülerinin denetlenmesi, yüz tespiti ve hizalanması, veri kümelerine ayrılması, özellik/şablon üretimi ve görüntü işleme deneyleri.
2. **Yaş-cinsiyet analizi ve demo:** HOG/LBP özellikleriyle eğitilen klasik modeller, isteğe bağlı DeepFace ve MediaPipe bileşenleri ve Streamlit arayüzü.

## Özellikler

- UTKFace verisi için görüntü denetimi ve ön işleme hattı.
- Haar Cascade tabanlı yüz tespiti ve göz konumlarına göre hizalama.
- Verinin eğitim, doğrulama ve test kümelerine ayrılması.
- HOG, LBP ve HOG+LBP özellik çıkarımı.
- SVM ve Random Forest tabanlı sınıflandırma/regresyon deneyleri.
- Yaş tahmini ve cinsiyet sınıflandırması.
- Parlaklık, kontrast, bulanıklık, gürültü ve JPEG sıkıştırması gibi görüntü koşullarında deneyler.
- Ön işleme ve çoklu işlem performans ölçümleri.
- Streamlit üzerinden görüntü yükleme ve analiz.
- İsteğe bağlı DeepFace tahmini ve MediaPipe yüz geometrisi ölçümü.

## Kullanılan yöntemler

| Bileşen | Yöntem / teknoloji | Kullanım amacı |
|---|---|---|
| Görüntü işleme | OpenCV | Görüntü okuma, yüz tespiti, hizalama ve dönüşümler |
| Özellik çıkarımı | HOG | Kenar ve gradyan tabanlı özellikler |
| Özellik çıkarımı | LBP | Yerel doku özellikleri |
| Makine öğrenmesi | SVM | Cinsiyet sınıflandırması ve yaş regresyonu |
| Makine öğrenmesi | Random Forest | Karşılaştırmalı sınıflandırma ve regresyon |
| Boyut indirgeme | PCA | Özellik uzayının boyutunu azaltma |
| Demo arayüzü | Streamlit | Görüntü yükleme ve sonuçları gösterme |
| Opsiyonel analiz | DeepFace | Alternatif yaş-cinsiyet tahmini |
| Opsiyonel geometri | MediaPipe | Yüz landmark/geometri ölçümleri |

Cinsiyet tahmini bir sınıflandırma, yaş tahmini ise regresyon problemi olarak ele alınır. Eğitim kodunda model seçimi eğitim ve doğrulama kümeleri üzerinden yapılır; test kümesi nihai değerlendirme için ayrılır.

## Depo yapısı

Aşağıdaki yapı, depoda bulunan ana klasör ve dosyaları özetler. Veri arşivleri ve bazı deney çıktıları `.gitignore` nedeniyle Git deposunda bulunmayabilir.

```text
ostimproje-birlesik/
├── data/
│   ├── assets/
│   ├── cache/                  # Harici veri paketinden sağlanır
│   ├── processed/
│   │   ├── master192/          # Harici veri paketinden sağlanır
│   │   └── test_robust/        # Harici veri paketinden sağlanır
│   └── splits/
├── models/
│   └── classical/              # Eğitilmiş model dosyaları ve seçim bilgisi
├── outputs/
│   ├── benchmarks/
│   ├── figures/
│   ├── predictions/
│   └── results/
├── src/
│   ├── classical/
│   │   ├── common.py
│   │   ├── evaluate.py
│   │   ├── predict.py
│   │   └── train.py
│   ├── align.py
│   ├── assets.py
│   ├── bench_scaling.py
│   ├── config.py
│   ├── data_loader.py
│   ├── enhance.py
│   ├── experiments.py
│   ├── integration.py
│   ├── landmarks.py
│   ├── lighting_strata.py
│   ├── preprocess.py
│   └── split_data.py
├── tests/
├── app.py
├── PILOT_KARAR.md
├── PROTOKOL.md
├── README.md
├── requirements-app.txt
└── requirements.txt
```

## Gereksinimler

- Python: Projenin tüm bağımlılıkları için uyumlu bir Python ortamı gerekir. Özellikle MediaPipe bileşeni için aşağıdaki opsiyonel kurulum notuna bakın.
- pip
- UTKFace veri dosyaları ve proje için hazırlanmış veri paketi
- Streamlit arayüzü için `requirements-app.txt` içindeki bağımlılıklar

`requirements.txt` temel veri işleme ve makine öğrenmesi paketlerini içerir. `requirements-app.txt` Streamlit arayüzünü ekler. Depodaki mevcut bağımlılık dosyaları tüm paketler için kesin sürüm sabitlemesi içermediğinden, farklı ortamlarda aynı kurulumun birebir tekrarlanacağı garanti edilmez.

## Kurulum

Komutları depo kök dizininde çalıştırın.

### 1. Sanal ortam oluşturma

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Temel paketleri yükleme

```bash
python -m pip install -r requirements.txt
```

### 3. Arayüz paketlerini yükleme

```bash
python -m pip install -r requirements-app.txt
```

### 4. Opsiyonel bileşenler

DeepFace backend'ini kullanmak için:

```bash
python -m pip install deepface
```

MediaPipe landmark/geometri işlevi için, proje notlarında belirtilen Python 3.12 ortamında:

```bash
python -m pip install mediapipe==0.10.21
```

Opsiyonel bileşenler kurulu değilse ilgili arayüz seçenekleri kullanılamaz. DeepFace modellerinin ağırlıkları ilk kullanım sırasında indirilebilir; bu işlem internet bağlantısı ve ek disk alanı gerektirebilir.

## Veri kümesinin hazırlanması

Büyük veri dosyaları ve önbellekler Git deposunda tutulmadığı için ayrıca edinilmelidir. Proje için sağlanan veri paketi:

[Google Drive – Proje veri paketi](https://drive.google.com/drive/folders/1Fdiw1KgCYF7m_DgOmrMSoK4FyZ7bmG9P?usp=sharing)

İndirilen arşivleri depo kök dizininde aşağıdaki hedeflere çıkarın:

| Arşiv | Hedef klasör | Açıklama |
|---|---|---|
| `master192.zip` | `data/processed/master192/` | 192×192 boyutlu işlenmiş ana görüntüler |
| `cache.zip` | `data/cache/` | Önceden oluşturulmuş NumPy önbellekleri |
| `test_robust.zip` | `data/processed/test_robust/` | Bozulma koşulları için hazırlanmış test görüntüleri |

Arşivlerin iç klasör yapısının hedef dizinlerle uyumlu olduğundan emin olun. Arşivlerin açılmasından sonra `data/splits/` altında eğitim, doğrulama ve test CSV dosyalarının bulunduğunu kontrol edin.

> Veri paketinin içeriği, dosya adları ve boyutları sürüme göre değişebilir. İndirme sonrasında klasör ve dosya adlarını depo içindeki yapılandırmayla (`src/config.py`) karşılaştırın.

## Uygulamayı çalıştırma

Depo kök dizininde, sanal ortam etkin durumdayken:

```bash
python -m streamlit run app.py
```

Streamlit başlatıldıktan sonra terminalde gösterilen yerel adresi tarayıcıda açın.

Arayüzde:
1. JPG, JPEG, PNG veya WEBP biçiminde bir görüntü yükleyin.
2. Kullanılacak analiz backend'ini seçin.
3. İsteğe bağlı olarak dayanıklılık veya landmark/geometri deneylerini etkinleştirin.
4. **Analiz et** düğmesine basın.
5. Gösterilen tahminleri ve uyarıları inceleyin.

Klasik model tahmini için `models/classical/` altında gerekli model dosyalarının bulunması gerekir. Model dosyaları yoksa önce eğitim adımlarını tamamlayın veya proje için sağlanan uyumlu model paketini yerleştirin.

**Önemli uygulama sınırlaması:** Mevcut arayüzde yüz hizalama başarısız olduğunda kare kırpma yöntemiyle görüntü hazırlanabilir. Eğitim verisinin yalnızca hizalanmış görüntülerle sınırlandırıldığı deneylerde bu giriş biçimi eğitim dağılımıyla aynı değildir. Bu nedenle hizalama yöntemi ve model girişinin uyumluluğu dikkate alınmalı; bu durum düzeltilmeden uygulama çıktıları eğitim test sonuçlarıyla eşdeğer kabul edilmemelidir.

## Eğitim ve değerlendirme

Klasik modellerin tam parametre aramasını çalıştırmak için depo kök dizininde:

```bash
python -m src.classical.train
```

Hızlı çalışma kontrolü için:

```bash
python -m src.classical.train --quick
```

> `--quick` seçeneği hızlı deneme/çalışma kontrolü içindir. Bu modun sonuçları nihai akademik performans sonucu olarak raporlanmamalıdır.

Eğitim sonrasında test değerlendirmesini çalıştırmak için:

```bash
python -m src.classical.evaluate
```

Eğitim ve değerlendirme komutlarının başarılı tamamlanması için veri bölümleri, önbellekler ve gerekli klasörlerin mevcut olması gerekir. Komut çıktılarında hata oluşursa önce veri yollarını ve bağımlılıkları kontrol edin.

### Veri yükleyici hakkında

`src/data_loader.py` içindeki `load_split()` fonksiyonu iki değer döndürür:

- `X`: Görüntü dizisi.
- `df`: Etiket ve metadata sütunlarını içeren DataFrame.

`only_aligned=True` kullanıldığında da dönüş sayısı ikidir; yalnızca `ok_aligned` kayıtlar döndürülür. Fonksiyonun mevcut `from config import *` importu nedeniyle, bu modül doğrudan `src.data_loader` adıyla içe aktarılmadan önce `src` klasörünün Python modül arama yolunda olması gerekir. Örnek:

```python
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data_loader import load_split

X_train, meta_train = load_split("train", only_aligned=True)
```

Bu örnek, depo kökünde bulunan bir Python dosyasından çalıştırılacak şekilde yazılmıştır.

## Deney sonuçları

Aşağıdaki sayılar deponun önceki README içeriğinde raporlanan deney sonuçlarıdır. Bu doküman düzenlemesi sırasında modeller yeniden eğitilmemiş ve metrikler bağımsız olarak yeniden hesaplanmamıştır. Teslimden önce sonuçların `outputs/` altındaki gerçek çıktı dosyaları ve kullanılan model dosyalarıyla tekrar doğrulanması önerilir.

### Veri ön işleme özeti

Önceki proje raporunda aşağıdaki sayılar belirtilmiştir:

| İşlem durumu | Görüntü sayısı | Oran |
|---|---:|---:|
| `ok_aligned` | 17.567 | %73,9 |
| `ok_unaligned` | 4.153 | %17,5 |
| `skipped_no_face` | 1.733 | %7,3 |
| `skipped_multi_face` | 317 | %1,3 |
| **Kullanılabilir (`ok_*`)** | **21.720** | **%91,4** |

Raporlanan veri ayrımı `seed=42` ile %70 eğitim, %15 doğrulama ve %15 test şeklindedir. Kümeler arası kayıt kesişiminin sıfır olduğu belirtilmiştir.

### Klasik model sonuçları

Önceki raporda hizalanmış test alt kümesi için aşağıdaki değerler verilmiştir:

| Model | Cinsiyet doğruluğu | Cinsiyet F1 | Yaş MAE (yıl) | ±5 yıl içinde tahmin |
|---|---:|---:|---:|---:|
| SVM | %91,03 | 0,9072 | 7,09 | %47,77 |
| Random Forest | %85,34 | 0,8483 | 9,73 | %36,27 |

Raporlanan yaş grubu MAE değerleri:

| Yaş grubu | Örnek sayısı | MAE (yıl) |
|---|---:|---:|
| 0–12 | 321 | 6,72 |
| 13–19 | 136 | 7,85 |
| 20–35 | 1.270 | 5,07 |
| 36–50 | 473 | 6,82 |
| 51–65 | 283 | 10,59 |
| 66+ | 136 | 19,85 |

Bu değerler, özellikle ileri yaş grubunda hata miktarının arttığına işaret etmektedir. Sonuçlar değerlendirilirken her yaş grubundaki örnek sayısı ve veri dağılımı da dikkate alınmalıdır.

### Dayanıklılık ve görüntü işleme deneyleri

Projede aşağıdaki görüntü koşullarının etkisi incelenmiştir:

- Orijinal görüntü
- Karanlık ve aşırı parlak görüntü
- Düşük kontrast
- Bulanıklık
- Gürültü
- Düşük JPEG kalitesi
- Yan gölge
- Döndürme/açı değişimi

Bu deneylerde kullanılan ölçüt, deney türüne göre yüz tespit/hizalama oranı, tahmin tutarlılığı veya etiketli veri mevcutsa model performans metriği olabilir. Etiketli gerçek hedefler kullanılmadan yalnızca tahminlerin değişimi inceleniyorsa sonuçlar **doğruluk ölçümü** olarak yorumlanmamalıdır.

### Ön işleme performansı

Önceki README'de yer alan benchmark raporunda 23.770 görüntülük tam ön işleme koşusu için yaklaşık 570,27 saniye süre, 41,68 görüntü/saniye hız ve 1.166,8 MB tepe bellek kullanımı bildirilmiştir. Bu değerler belirli bir donanım ve yazılım ortamına aittir; farklı sistemlerde değişebilir.

## Sınırlamalar

- UTKFace verisi gerçek dünya görüntülerinden oluştuğu için yaş, ışık, poz, görüntü kalitesi ve demografik gruplar bakımından dağılım farklılıkları içerir.
- Yaş tahmini kesin yaş bilgisi değil, görüntüden üretilen yaklaşık bir model tahminidir.
- Cinsiyet sınıflandırması veri kümesindeki etiketlerin sınırlamalarını taşır; model çıktısı kişinin toplumsal cinsiyet kimliğini belirlemez.
- Yüz tespiti veya göz hizalama başarısız olabilir. Hizasız görüntülerde performansın düşmesi beklenebilir.
- Eğitimde kullanılan ön işleme ile uygulamadaki ön işleme aynı değilse test metrikleri uygulama performansını temsil etmeyebilir.
- Küçük alt gruplardaki metrikler yüksek belirsizlik taşıyabilir.
- Robustness tutarlılık deneyi, etiketli test verisiyle ölçülen doğrulukla aynı şey değildir.
- DeepFace ve MediaPipe opsiyonel bileşenlerdir; sürüm ve model ağırlığı farklılıkları sonuçları etkileyebilir.

## Tekrarlanabilirlik ve raporlama

Akademik değerlendirme için aşağıdaki bilgilerin deney çıktılarıyla birlikte saklanması önerilir:

- Python ve paket sürümleri.
- İşletim sistemi ve donanım bilgileri.
- Veri kümesi sürümü ve kullanılan dosya listesi.
- Eğitim/ doğrulama/test ayrımının rastgelelik tohumu.
- Eğitim komutu ve `--quick` seçeneğinin kullanılıp kullanılmadığı.
- Model seçimi, özellik kümesi ve hiperparametreler.
- Test metriklerinin üretildiği model dosyaları.
- Deneylerin ham CSV/JSON çıktıları.

Nihai raporda yalnızca tam eğitim ve ayrılmış test kümesiyle elde edilen, yeniden üretilebilir sonuçlar kullanılmalıdır. Hızlı deneme sonuçları nihai performans tablosuna dahil edilmemelidir.

## Katkı ve kaynaklar

Bu depo, farklı aşamalarda geliştirilmiş veri hazırlama, klasik makine öğrenmesi ve demo bileşenlerini bir araya getiren birleşik bir çalışmadır. Kaynak kod ve deneylerde katkısı bulunan kişi ve depoların atıfları, ilgili kaynak dosyalar ve proje kayıtlarıyla birlikte korunmalıdır.

- Birleşik proje deposu: https://github.com/UmutcanFindik/ostimproje-birlesik
- UTKFace veri kümesi hakkında bilgi: https://susanqq.github.io/UTKFace/
- Streamlit dokümantasyonu: https://docs.streamlit.io/
- OpenCV dokümantasyonu: https://docs.opencv.org/
- scikit-learn dokümantasyonu: https://scikit-learn.org/stable/

## Lisans ve veri kullanımı

Bu depoda açık bir lisans dosyası bulunmuyorsa, kodun lisans koşulları ayrıca belirtilmeden yeniden dağıtım izni varmış gibi kabul edilmemelidir. UTKFace veri kümesinin kullanım koşulları da veri kaynağından kontrol edilmelidir. Üçüncü taraf kütüphaneler kendi lisanslarına tabidir.
