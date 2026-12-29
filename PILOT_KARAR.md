# PILOT_KARAR.md
# Yüz Tespiti ve Hizalama Pilot Testi — Parametre Seçim Kararı

## 1. Amaç ve kapsam

Bu belge, UTKFace görüntüleri üzerinde kullanılan Haar Cascade tabanlı yüz tespit ve hizalama hattı için gerçekleştirilen pilot parametre karşılaştırmasını, seçilen ayarları ve karar gerekçelerini kayıt altına alır.

Pilot çalışmanın amacı:

- Yüz tespit başarısını ve görüntülerin işlenebilirlik oranını karşılaştırmak,
- Çoklu yüz tespitinden kaynaklanan gereksiz elemeleri azaltmak,
- Göz tespiti ve hizalama başarısını yüksek tutmak,
- İşlem süresini kabul edilebilir seviyede korumak,
- Nihai veri hazırlama hattında kullanılacak dedektör parametrelerini belirlemektir.

Bu belge, pilotta gözlenen sonuçları kaydeder. Pilot sonuçları nihai model performansını (yaş MAE veya cinsiyet doğruluğu) göstermez; yalnızca yüz tespit/ön işleme hattının davranışını değerlendirir.

## 2. Seçilen parametreler

`src/config.py` içindeki `DET` yapılandırması için seçilen değerler:

```python
DET = dict(
    max_side=1000,
    scale=1.1,
    min_neighbors=6,
    min_frac=0.05,
    min_px=40,
    lowres_px=64,
    amb_ratio=0.7,
    chain=2,
)
```

### 2.1 Parametrelerin anlamı

| Parametre | Seçilen değer | Açıklama |
|---|---:|---|
| `max_side` | 1000 | İşleme öncesinde görüntünün en uzun kenarı için kullanılan üst sınır |
| `scale` | 1.1 | Haar Cascade ölçek katsayısı |
| `min_neighbors` | 6 | Bir yüz adayının kabul edilmesi için gereken komşu dikdörtgen sayısı |
| `min_frac` | 0.05 | Görüntü boyutuna göre minimum yüz boyutu eşiği |
| `min_px` | 40 | Dedektör için minimum piksel boyutu |
| `lowres_px` | 64 | Düşük çözünürlüklü yüz işaretlemesinde kullanılan eşik |
| `amb_ratio` | 0.7 | Çoklu yüz adaylarında belirsizlik değerlendirme oranı |
| `chain` | 2 | İki Haar yüz cascade seçeneğinin birlikte değerlendirilmesi |

Parametrelerin uygulamadaki kesin etkisi, `src/config.py` ve ilgili tespit fonksiyonlarının mevcut implementasyonuna bağlıdır. Bu tabloda değerlerin proje yapılandırmasındaki karşılıkları açıklanmıştır.

## 3. Pilot ızgara deneyi

### 3.1 Deney kapsamı

`pilot_grid.csv` dosyasında raporlanan karşılaştırma ilk 500 görüntü üzerinden yapılmıştır. Aşağıdaki tablo, mevcut proje karar belgesinde kaydedilmiş pilot sonuçlarını aktarır.

| `chain` | `min_neighbors` | `min_frac` | `face_found` | `no_face` | `multi_skip` | `multi_resolved` | `aligned` | `ok_total` | `ms_median` | `ms_p95` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 5 | 0.05 | 0.950 | 0.050 | 0.020 | 0.134 | 0.754 | 0.930 | 48.19 | 129.34 |
| 2 | 6 | 0.05 | 0.938 | 0.062 | 0.010 | 0.112 | 0.758 | 0.928 | 48.08 | 141.40 |
| 2 | 3 | 0.08 | 0.964 | 0.036 | 0.038 | 0.184 | 0.740 | 0.926 | 43.77 | 95.69 |
| 2 | 6 | 0.08 | 0.934 | 0.066 | 0.010 | 0.098 | 0.758 | 0.924 | 45.89 | 111.44 |
| 1 | 5 | 0.05 | 0.936 | 0.064 | 0.020 | 0.134 | 0.750 | 0.916 | 49.95 | 132.05 |

**Metrik açıklamaları:**

- `face_found`: En az bir yüz adayı bulunan görüntülerin oranı.
- `no_face`: Yüz bulunamayan görüntülerin oranı.
- `multi_skip`: Çoklu yüz belirsizliği nedeniyle elenen görüntülerin oranı.
- `multi_resolved`: Çoklu yüz adayları arasından baskın yüz seçilerek işleme alınan görüntülerin oranı.
- `aligned`: Başarılı yüz hizalaması elde edilen görüntülerin oranı.
- `ok_total`: İşleme hattında kabul edilen görüntülerin oranı.
- `ms_median`: Görüntü başına medyan işlem süresi (milisaniye).
- `ms_p95`: Görüntü başına 95. yüzdelik işlem süresi (milisaniye).

Oranlar, pilot çıktı dosyasında raporlandıkları biçimde verilmiştir. Süreler donanım, OpenCV sürümü ve çalışma koşullarına göre değişebilir.

### 3.2 Karşılaştırmanın yorumu

- `chain=2`, `chain=1` ile karşılaştırıldığında raporlanan `ok_total` oranını `%91,6` seviyesinden `%93,0` seviyesine çıkarmıştır (karşılaştırılan satırlarda `min_neighbors=5`, `min_frac=0.05`). Medyan süre ise yaklaşık 49,95 ms'den 48,19 ms'ye düşmüştür.
- `min_neighbors=6`, `min_neighbors=5` ayarına kıyasla `multi_skip` oranını `%2,0` seviyesinden `%1,0` seviyesine düşürmüş; `aligned` oranını `%75,4` seviyesinden `%75,8` seviyesine çıkarmıştır. `ok_total` oranı `%93,0`'dan `%92,8`'e gerilemiştir.
- `min_neighbors=3`, karşılaştırılan satırlar içinde daha yüksek `face_found` (`%96,4`) ve daha düşük medyan süre (43,77 ms) sağlamıştır. Bununla birlikte `multi_skip` oranı `%3,8` ile daha yüksektir ve hizalama oranı `%74,0` seviyesindedir.
- `min_frac=0.08` ile `min_neighbors=6` kullanıldığında `multi_skip` oranı düşük kalmış, ancak `ok_total` `%92,4` olmuştur. `min_frac=0.05` ayarındaki `%92,8` kabul oranına göre daha düşüktür.

### 3.3 Seçim kararı

Nihai pilot yapılandırması olarak aşağıdaki kombinasyon seçilmiştir:

- `chain=2`
- `min_neighbors=6`
- `min_frac=0.05`
- `amb_ratio=0.7`

Kararın temel gerekçesi, en yüksek tekil yüz bulma oranını hedeflemek yerine kabul oranı, hizalama oranı ve çoklu yüz kaynaklı yanlış eleme riskini birlikte dengelemektir.

`min_neighbors=6` ayarı, `min_neighbors=5` seçeneğine göre kabul oranında yalnızca 0,2 yüzde puanlık düşüş karşılığında `multi_skip` oranını yarıya indirmiştir. Bu nedenle daha temkinli yüz kabul davranışı tercih edilmiştir.

## 4. Elle contact sheet incelemesi

Pilot kapsamında oluşturulan contact sheet görselleri için mevcut karar kaydında aşağıdaki gözlemler yer almaktadır:

### 4.1 `sheet_aligned.jpg`

- İncelenen görüntü sayısı: 40
- Kayıtta doğru kişi/yüz bölgesinin seçildiği belirtilen örnek: 40/40
- Gözlem: Yeşil kutular yüz ve göz bölgesini kapsayacak şekilde değerlendirilmiştir.

Bu sonuç, yalnızca incelenen 40 örneğe ait manuel gözlemdir; tüm veri kümesi için %100 doğruluk iddiası olarak yorumlanmamalıdır.

### 4.2 `sheet_multi_face.jpg`

- İncelenen görüntü sayısı: 19
- Yaklaşık 4 görüntüde gerçek çoklu/belirsiz yüz durumu gözlenmiştir.
- Yaklaşık 15 görüntüde tek baskın yüz bulunmasına rağmen arka plan veya doku kaynaklı yanlış pozitif adaylar gözlenmiştir.

Mevcut pilot notlarında `min_neighbors=6` ayarının bu tür yanlış pozitifleri azaltmak için tercih edildiği belirtilmektedir. Bu sayılar yaklaşık manuel gözlemlerdir; etiketlenmiş kapsamlı bir hata analizi yerine geçmez.

### 4.3 `sheet_no_face.jpg`

- İncelenen görüntü sayısı: 40
- Mevcut notta görüntülerin tamamına yakınında gerçek yüz bulunduğu belirtilmiştir.
- Olası kaçırma nedenleri: yan profil, baş eğikliği, bebek yüzleri, el/nesne ile kısmi kapanma, düşük kontrast ve gölge.

Bu gözlem, Haar Cascade tabanlı yaklaşımın belirli poz ve görüntü kalitesi koşullarında yüz kaçırabileceğini göstermektedir.

## 5. Yüz eleme ve kabul politikası

Pilot kararında kullanılan işleme politikası aşağıdaki şekilde özetlenmiştir:

| Durum | İşlem |
|---|---|
| Görüntü çözümlenemiyor | `skipped_unreadable` |
| Yüz bulunamıyor | `skipped_no_face` |
| Tek yüz bulunuyor | `ok_*` akışına alınır |
| Çoklu yüz var, baskın kişi belirlenebiliyor | Skorlamayla baskın yüz seçilir; `multi_face_resolved=1` |
| İkinci yüz skoru birinci yüz skorunun `amb_ratio` oranını aşıyor | `skipped_multi_face` |
| Yüz boyutu 64 pikselin altında | `low_res=1` işaretlenir; kayıt otomatik olarak elenmez |

Çoklu yüz seçiminde kullanılan skor, proje karar notunda aşağıdaki biçimde tanımlanmıştır:

```text
skor = alan * (1 - merkeze uzaklık)
```

Bu skorun kesin hesaplanma biçimi ve uzaklığın normalizasyonu için uygulamadaki `choose_face()` fonksiyonu esas alınmalıdır.

**Önemli:** Düşük çözünürlüklü yüzleri tutmak, bu görüntülerin model açısından aynı kalitede olduğu anlamına gelmez. `low_res` etiketi eğitim ve değerlendirme analizlerinde ayrıca incelenmelidir.

## 6. `amb_ratio` kararı

`amb_ratio=0.7` değeri korunmuştur.

Mevcut pilot karar notuna göre çoklu yüz elemesinde gözlenen yanlış pozitiflerin temel kaynağı `amb_ratio` değerinden ziyade `min_neighbors=5` ayarında ortaya çıkan küçük yanlış yüz kutularıdır. Bu nedenle belirsizlik oranını değiştirmek yerine `min_neighbors=6` seçilmiştir.

Bu karar, pilotta gözlenen örnekler için verilmiştir. Farklı veri dağılımlarında aynı eşik yeniden değerlendirilmelidir.

## 7. Yedek dedektör kararı

Seçilen ayarlarda pilotta raporlanan `no_face` oranı `%6,2`'dir. Bu değer, proje karar notunda belirlenen `%10` eşiğinin altında kalmıştır.

Bu nedenle mevcut proje kapsamı ve klasik görüntü işleme odağı dikkate alınarak yedek DNN tabanlı YuNet dedektörünün ana hatta eklenmemesine karar verilmiştir. Ana yüz tespit yöntemi Haar Cascade olarak korunmuştur.

Bu kararın kapsamı sınırlıdır:

- `%6,2` değeri ilk 500 görüntülük pilot satırındaki orandır; tüm veri kümesinin kesin kaçırma oranı değildir.
- YuNet'in kullanılmaması, Haar Cascade'in tüm poz ve ışık koşullarında yeterli olduğu anlamına gelmez.
- İleride farklı veri veya kullanım senaryosu hedeflenirse yedek dedektör kararı yeniden ele alınmalıdır.

## 8. 1.000 görüntülük final pilotun durumu

Mevcut depo karar kaydında, `config.DET` güncellendikten sonra `pilot.py` ile 1.000 görüntülük final pilotun çalıştırılması ve `by_part` tablosunun bu belgeye eklenmesi gerektiği belirtilmiştir.

Bu rapor hazırlanırken söz konusu 1.000 görüntülük final pilotun terminal çıktısı veya `by_part` tablosu doğrulanmış bir kaynak olarak mevcut değildir. Bu nedenle final pilotun tamamlandığı iddia edilmemektedir.

**Final pilot tamamlandığında bu bölüme eklenmesi gereken bilgiler:**

- Çalıştırılan komut ve tarih,
- Kullanılan kod sürümü/commit,
- Kullanılan `DET` parametreleri,
- Toplam işlenen görüntü sayısı,
- Parça (`by_part`) bazında sonuçlar,
- `face_found`, `no_face`, `multi_skip`, `multi_resolved`, `aligned` ve `ok_total` oranları,
- Medyan ve p95 işlem süreleri,
- İlk 500 görüntülük pilotla karşılaştırma,
- Varsa hata ve istisna kayıtları.

Final pilot çıktısı elde edildiğinde tablo aşağıdaki şablonla doldurulmalıdır:

| Parça | Görüntü sayısı | `face_found` | `no_face` | `multi_skip` | `multi_resolved` | `aligned` | `ok_total` | Medyan süre (ms) | p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bölüm 1 | Çalıştırma sonrası eklenecek | — | — | — | — | — | — | — | — |
| Bölüm 2 | Çalıştırma sonrası eklenecek | — | — | — | — | — | — | — | — |
| Toplam | Çalıştırma sonrası eklenecek | — | — | — | — | — | — | — | — |

Bu tablo, gerçek terminal/CSV çıktıları elde edilmeden tahmini değerlerle doldurulmamalıdır.

## 9. Son karar

İlk 500 görüntü üzerinde raporlanan pilot ızgara sonuçları ve sınırlı manuel contact sheet incelemesi dikkate alınarak aşağıdaki parametreler seçilmiştir:

```python
DET = dict(
    max_side=1000,
    scale=1.1,
    min_neighbors=6,
    min_frac=0.05,
    min_px=40,
    lowres_px=64,
    amb_ratio=0.7,
    chain=2,
)
```

Bu seçimde öncelik, yüz kabul oranı ile hizalama oranını korurken çoklu yüz kaynaklı yanlış kabul/eleme riskini azaltmaktır. Yedek YuNet dedektörü, pilotta raporlanan `%6,2` yüz bulunamama oranının belirlenen `%10` eşiğinin altında olması ve çalışmanın klasik görüntü işleme kapsamı nedeniyle ana hatta eklenmemiştir.

**Kararın geçerlilik sınırı:** Bu karar ilk 500 görüntülük pilot ızgara sonuçları ve belirtilen manuel örnek incelemelerine dayanır. 1.000 görüntülük final pilotun sonuçları doğrulanıp bu belgeye eklenmeden, seçimin daha geniş örneklemde aynı performansı verdiği ileri sürülmemelidir.

---

## 10. İlgili dosyalar

- `src/config.py` — Dedektör parametreleri
- `src/preprocess.py` — Ön işleme ve yüz tespit akışı
- `src/align.py` — Yüz hizalama işlemleri
- `pilot.py` — Pilot çalıştırma betiği (depodaki gerçek konum ve kullanım biçimi kontrol edilmelidir)
- `pilot_grid.csv` — İlk 500 görüntülük parametre karşılaştırması
- `sheet_aligned.jpg` — Hizalanmış örneklerin manuel incelemesi
- `sheet_multi_face.jpg` — Çoklu yüz örneklerinin manuel incelemesi
- `sheet_no_face.jpg` — Yüz bulunamayan örneklerin manuel incelemesi
