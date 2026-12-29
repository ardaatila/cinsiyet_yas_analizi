# TEKNİK DENETİM (AUDIT) RAPORU
## UTKFace Yüz Analizi – Birleştirilmiş Proje

**Proje deposu:** https://github.com/UmutcanFindik/ostimproje-birlesik  
**Denetim tarihi:** 29.12.2026  
**Denetim türü:** Kaynak kod ve dokümantasyon üzerinden statik teknik inceleme  
**İncelenen dal:** `main`  
**Rapor sürümü:** 1.0

---

## 1. Yönetici Özeti

Bu rapor, UTKFace veri kümesi üzerinde yüz görüntülerinin ön işlenmesi, yüz hizalama, HOG/LBP özellik çıkarımı, klasik makine öğrenmesi ile yaş tahmini ve cinsiyet sınıflandırması, dayanıklılık deneyleri ve Streamlit arayüzü içeren birleşik projenin teknik açıdan değerlendirilmesi amacıyla hazırlanmıştır.

İnceleme kapsamında depo dokümantasyonu ile birlikte `app.py`, `src/data_loader.py`, `src/integration.py`, `src/preprocess.py`, `src/align.py`, `src/classical/train.py`, `src/classical/evaluate.py`, `models/classical/selected.json`, `PILOT_KARAR.md` ve `PROTOKOL.md` dosyalarının erişilebilen içerikleri değerlendirilmiştir.

Proje; veri hazırlama, deney protokolü, klasik makine öğrenmesi ve kullanıcı arayüzünü tek bir depoda birleştirmesi bakımından kapsamlıdır. Bununla birlikte, teslim öncesinde ele alınması gereken bazı teknik riskler belirlenmiştir. En önemli bulgu, depodaki mevcut `selected.json` dosyasının modellerin `quick: true` modunda eğitildiğini göstermesidir. Eğitim betiği bu modu hızlı deneme amacıyla tanımlamakta ve sonuçlarının nihai rapora alınmaması gerektiğini açıkça belirtmektedir.

İkinci önemli bulgu, veri hazırlama hattındaki yüz tespit/hizalama mantığı ile Streamlit uygulamasında kullanılan yüz hazırlama mantığının birebir aynı olmamasıdır. Uygulama, göz hizalaması yapılamadığında kare kırpma çıktısını da klasik modele verebilmektedir. Bu nedenle uygulama tahminlerinin, yalnızca hizalanmış test örnekleri üzerinden raporlanan metriklerle aynı koşullarda elde edildiği varsayılmamalıdır.

**Genel değerlendirme:** Proje yapısal olarak geliştirilebilir ve akademik çalışma için anlamlı bir kapsam sunmaktadır. Ancak nihai teslimden önce aşağıda belirtilen kritik bulguların giderilmesi ve gerekli testlerin çalıştırılarak kanıtlanması önerilir.

## 2. Denetimin Amacı ve Kapsamı

Denetimin amacı:

- Kaynak kod ile dokümantasyonun birbiriyle tutarlılığını incelemek,
- Veri hazırlama, eğitim, değerlendirme ve uygulama adımlarındaki olası uyumsuzlukları belirlemek,
- Model sonuçlarının akademik olarak doğru yorumlanmasını etkileyebilecek riskleri tespit etmek,
- Kurulum, hata yönetimi ve tekrarlanabilirlik açısından iyileştirme alanlarını belirlemek,
- Teslim öncesi uygulanabilir bir düzeltme listesi oluşturmaktır.

### 2.1 İncelenen bileşenler

| Bileşen | İncelenen dosya / alan |
|---|---|
| Kullanıcı arayüzü | `app.py` |
| Veri yükleme | `src/data_loader.py` |
| Uygulama entegrasyonu | `src/integration.py` |
| Görüntü ön işleme | `src/preprocess.py` |
| Yüz hizalama | `src/align.py` |
| Model eğitimi | `src/classical/train.py` |
| Model değerlendirme | `src/classical/evaluate.py` |
| Model seçimi | `models/classical/selected.json` |
| Deney protokolü | `PROTOKOL.md` |
| Pilot kararları | `PILOT_KARAR.md` |
| Proje dokümantasyonu | `README.md` |
| Bağımlılıklar | `requirements.txt`, `requirements-app.txt` |

### 2.2 Denetim yöntemi ve sınırlamalar

Bu rapor, GitHub deposunda erişilebilen dosyaların statik incelemesine dayanmaktadır. Denetim sırasında proje yerel bir bilgisayarda kurulup çalıştırılmamış; veri arşivleri indirilmemiş; model eğitimi, test komutları, Streamlit arayüzü veya otomatik test paketi fiilen yürütülmemiştir.

Bu nedenle:

- Kaynak kodda doğrudan görülebilen hususlar **kod incelemesi bulgusu** olarak belirtilmiştir.
- README veya proje dokümanlarında yazan metrikler **raporlanmış sonuç** olarak ele alınmıştır; bu denetimde bağımsız olarak yeniden hesaplanmamıştır.
- Çalıştırılması gereken kontroller **doğrulama gereksinimi** olarak listelenmiştir.
- Çalıştırılmamış testler başarılı olarak gösterilmemiştir.

Bu rapor bir güvenlik penetrasyon testi, bağımsız model validasyonu veya veri kümesi adli incelemesi değildir.

## 3. Bulgular ve Önerilen Düzeltmeler

Önem dereceleri şu şekilde kullanılmıştır:

- **Kritik:** Nihai model sonuçlarının geçerliliğini veya uygulamanın doğru kullanımını doğrudan etkileyebilir.
- **Yüksek:** Çalıştırma, hata yönetimi, tutarlılık veya yeniden üretilebilirlik açısından önemli risk oluşturur.
- **Orta:** Dokümantasyon, kullanılabilirlik veya bakım kalitesini etkiler.
- **Düşük:** İyileştirme niteliğindedir.

### AUD-01 — Seçili modeller hızlı eğitim modunda işaretlenmiş

**Önem derecesi:** Kritik  
**İlgili dosyalar:** `models/classical/selected.json`, `src/classical/train.py`, `src/classical/evaluate.py`

Mevcut `selected.json` dosyasında `quick` alanı `true` olarak tanımlanmıştır. Eğitim betiğinde `--quick` seçeneği hızlı duman testi/çalışma kontrolü amacıyla açıklanmıştır. Bu modda daha az hiperparametre adayı ve daha düşük sayıda Random Forest ağacı kullanılmaktadır. Değerlendirme betiği de seçili modellerin quick modda eğitildiğini tespit ettiğinde sonuçların raporlanmaması gerektiğine ilişkin uyarı vermektedir.

**Risk:** Depodaki mevcut model dosyaları bu seçim bilgisiyle kullanılıyorsa, README veya raporda verilen nihai performans değerlerinin bu model paketinden elde edildiği doğrulanmış sayılmaz.

**Önerilen işlem:**

1. Tam eğitim komutunu çalıştırın: `python -m src.classical.train`
2. Eğitim çıktısında seçilen modelleri ve parametreleri kaydedin.
3. `selected.json` dosyasının eğitim tarafından `quick: false` olarak yeniden oluşturulduğunu kontrol edin.
4. Ardından `python -m src.classical.evaluate` komutunu çalıştırın.
5. Nihai rapordaki metrikleri yeni test çıktılarından alın.
6. Eski ve yeni model dosyalarının karışmaması için eğitim öncesi/sonrası dosya tarihlerini veya sürüm/hash bilgilerini kaydedin.

`selected.json` içindeki `quick` değerini elle `false` yapmak yeterli değildir; tam eğitim gerçekten çalıştırılmalıdır.

### AUD-02 — Eğitim ön işleme hattı ile Streamlit ön işleme hattı aynı değil

**Önem derecesi:** Kritik  
**İlgili dosyalar:** `src/preprocess.py`, `src/align.py`, `src/integration.py`, `app.py`

Veri hazırlama hattında iki yüz cascade'i ve iki göz cascade'i kullanılmaktadır. Çoklu yüz durumunda yüz kutuları alan ve merkeze uzaklık ölçütüyle sıralanmakta, belirsizlik eşiği aşılırsa örnek elenmektedir. Göz tespitinden sonra `warp_to_template()` ile hizalama yapılmakta; gözler bulunamazsa `square_crop()` uygulanarak kayıt `ok_unaligned` olarak işaretlenmektedir.

Streamlit entegrasyonunda ise tek yüz cascade'i ve tek göz cascade'i kullanılmaktadır. Birden fazla yüz tespit edildiğinde en büyük alanlı yüz seçilmektedir. Gözler güvenilir biçimde bulunamazsa kare kırpma uygulanmakta ve `kare_kirpma` etiketiyle görüntü döndürülmektedir.

**Risk:** Eğitim ve uygulama aşamalarında farklı yüz seçimi, göz tespiti ve hizalama kararları alınabilir. Bu durum modelin uygulamada gördüğü girişlerin eğitim/validasyon/test aşamalarındaki girişlerle dağılım bakımından farklılaşmasına neden olabilir.

**Önerilen işlem:**

1. Eğitimdeki yüz tespit ve hizalama işlevlerini uygulama tarafından da kullanılan ortak bir modüle taşıyın.
2. Cascade sayısı, parametreleri, çoklu yüz kararı, göz bölgesi ve hedef göz koordinatlarını tek kaynaktan yönetin.
3. Aynı test görüntüsü için eğitim ön işleme hattı ve uygulama hattının ürettiği çıktıları karşılaştıran bir regresyon testi ekleyin.
4. İki hattın çıktıları aynı değilse farkı ölçün ve kabul edilebilir toleransı belgeleyin.

### AUD-03 — Hizalanmamış kare kırpma çıktısı klasik modele verilebiliyor

**Önem derecesi:** Kritik  
**İlgili dosyalar:** `src/integration.py`, `app.py`, `src/classical/train.py`, `src/classical/evaluate.py`

`FacePipeline.prepare()` göz hizalaması başarısız olduğunda `kare_kirpma` yöntemiyle görüntü hazırlayıp döndürmektedir. `app.py` ise hazırlanan görüntüyü, hizalama yönteminden bağımsız olarak klasik model tahmin fonksiyonuna göndermektedir.

Model eğitiminde kullanılan veri yükleyici ve değerlendirme kodu hizalanmış örnekler ile hizalanmamış örnekleri ayrı ele almaktadır. Değerlendirme betiğinde hizalanmamış test örnekleri ayrıca raporlanmaktadır.

**Risk:** Uygulama, hizalanmamış görüntüleri klasik modele verdiğinde kullanıcıya gösterilen tahmin, hizalanmış test kümesinde ölçülen performansla aynı koşullarda elde edilmemiş olur.

**Önerilen işlem:**

- En güvenli seçenek, klasik model için yalnızca `haar_eyes` ile hizalanmış girişleri kabul etmektir.
- Hizalama başarısızsa tahmin üretmek yerine kullanıcıya daha önden, net ve tek yüz içeren bir görüntü yüklemesi gerektiği bildirilmelidir.
- Hizasız girişlerde tahmin sunulacaksa bu senaryo ayrı bir deney olarak değerlendirilip performansı ayrı raporlanmalıdır.
- Arayüzde kullanılan hizalama yöntemi sonuç bölümünde açıkça gösterilmelidir.

### AUD-04 — README içindeki `load_split()` örneği fonksiyonun dönüşüyle uyuşmuyor

**Önem derecesi:** Yüksek  
**İlgili dosyalar:** `README.md`, `src/data_loader.py`

`load_split()` fonksiyonu iki değer döndürmektedir: görüntü dizisi `X` ve metadata/etiket DataFrame'i `df`. `only_aligned=True` seçeneği de dönüş sayısını üçe çıkarmamakta, yine iki değer döndürmektedir.

Buna karşılık README'deki örnek üç değişkene atama yapmaktadır:

`X_train, y_train, meta_train = load_split("train", only_aligned=True)`

**Risk:** README örneğini doğrudan çalıştıran kullanıcı `ValueError: not enough values to unpack` hatası alabilir.

**Önerilen işlem:**

Örnek iki değişkene göre düzenlenmelidir:

```python
X_train, meta_train = load_split(
    "train",
    only_aligned=True
)
```

Yaş ve cinsiyet etiketleri gerekiyorsa `meta_train["age"]` ve `meta_train["gender"]` sütunlarından alınmalıdır.

### AUD-05 — Veri yükleyicide modül import yolu kırılgan

**Önem derecesi:** Yüksek  
**İlgili dosya:** `src/data_loader.py`

`src/data_loader.py` içinde `from config import *` kullanılmıştır. Bu import, `src` klasörünün Python modül arama yolunda olmasına bağlıdır. README'deki `from src.data_loader import load_split` biçimindeki doğrudan kullanımda proje kök dizini tek başına Python arama yolundaysa `config` modülü bulunamayabilir.

**Risk:** Modülün farklı çalışma dizinlerinden veya farklı komut biçimlerinden çağrılması import hatasına yol açabilir.

**Önerilen işlem:**

- Paket içi import yapısını tutarlı hale getirin.
- `src` klasörünü açık bir Python paketi olarak düzenleyin.
- Modülleri proje kökünden `python -m ...` yaklaşımıyla çalıştırın.
- Temiz bir sanal ortamda README'deki tüm import örneklerini doğrulayın.

### AUD-06 — Bozuk veya okunamayan görsel yükleme hatası yeterince erken ele alınmıyor

**Önem derecesi:** Yüksek  
**İlgili dosya:** `app.py`

Yüklenen dosya `Image.open(uploaded).convert("RGB")` ile okunmaktadır. Bu işlem, genel hata yakalama bloğunun dışında yer almaktadır. Dosya uzantısı izin verilen türlerden biri olsa bile dosya içeriği bozuk veya geçersiz olabilir.

**Risk:** Bozuk görsel yüklenmesi durumunda kullanıcıya kontrollü bir hata mesajı sunulamayabilir ve Streamlit uygulamasında beklenmeyen hata oluşabilir.

**Önerilen işlem:**

- Görsel açma ve RGB dönüşümünü `try/except` ile koruyun.
- Görselin boyutunu, kanal sayısını ve boş olup olmadığını doğrulayın.
- Desteklenmeyen veya bozuk dosyada kullanıcıya yeniden yükleme önerisi verin.
- Teknik hata ayrıntılarını geliştirici loguna yazın; kullanıcı ekranında kısa ve anlaşılır mesaj gösterin.

### AUD-07 — Uygulamada çoklu yüz kararı eğitim hattından farklı

**Önem derecesi:** Yüksek  
**İlgili dosyalar:** `src/preprocess.py`, `src/integration.py`

Ön işleme hattı birden fazla yüz tespit edildiğinde yüzleri skorlayıp belirsizlik durumunu kontrol etmektedir. Uygulama entegrasyonu ise doğrudan en büyük yüz kutusunu seçmektedir.

**Risk:** Birden fazla kişinin bulunduğu görüntülerde uygulama, eğitim hattının eleyeceği veya belirsiz kabul edeceği bir yüzü analiz edebilir.

**Önerilen işlem:**

- Eğitimdeki `choose_face()` karar mantığını uygulamada da kullanın.
- Birden fazla benzer büyüklükte yüz varsa otomatik tahmin yapmak yerine kullanıcıdan tek yüz içeren görsel isteyin.
- Çoklu yüz davranışını tek yüz, iki benzer yüz ve baskın tek yüz senaryolarıyla test edin.

### AUD-08 — Pilot karar belgesinde tamamlanmamış final pilot bölümü bulunuyor

**Önem derecesi:** Orta  
**İlgili dosya:** `PILOT_KARAR.md`

Belgede 500 görüntülük pilot ızgara sonuçları ve elle incelenen örnekler açıklanmaktadır. Bununla birlikte 1.000 görüntülük final pilot çalıştırıldığında `by_part` tablosunun ekleneceği belirtilmektedir.

**Risk:** Belge, final pilotun tamamlanıp tamamlanmadığı konusunda belirsizlik oluşturmaktadır.

**Önerilen işlem:**

- 1.000 görüntülük final pilot gerçekten çalıştırıldıysa komut, tarih, örnek sayısı ve `by_part` sonuçlarını ekleyin.
- Çalıştırılmadıysa gelecek zamanlı ifadeyi korumak yerine pilotun mevcut durumunu açıkça belirtin.
- 500 ve 1.000 görüntülük deneyleri birbirine karıştırmayın.
- Deney çıktılarının dosya konumunu belirtin.

### AUD-09 — Cinsiyet sınıfı etiketinin arayüzdeki metin karşılığı doğrulanmalı

**Önem derecesi:** Yüksek  
**İlgili dosya:** `app.py`

Arayüzde `gender == 1` çıktısı doğrudan “Kadın”, diğer sınıf ise “Erkek” olarak gösterilmektedir.

**Risk:** Eğitim etiketlerinin sayısal kodlaması bu eşlemeyle aynı değilse tahmin sınıfı doğru olsa bile kullanıcıya yanlış metin gösterilir.

**Önerilen işlem:**

- Veri kümesindeki `gender` kodlamasını ve eğitim etiketlerini doğrulayın.
- Model eğitiminde kullanılan sınıf sırasını model dosyası veya metadata içinde saklayın.
- Arayüzde sabit varsayım yerine doğrulanmış sınıf eşlemesini kullanın.
- Her iki sınıf için bilinen etiketli örneklerle arayüz testi yapın.

Bu bulgu, mevcut eşlemenin kesin olarak ters olduğu anlamına gelmez; kaynak etiket kodlamasıyla doğrulanması gereken bir kontrol noktasıdır.

### AUD-10 — Model performans tabloları mevcut model paketinden yeniden üretilmeli

**Önem derecesi:** Kritik  
**İlgili dosyalar:** `README.md`, `src/classical/train.py`, `src/classical/evaluate.py`, `models/classical/selected.json`

README'de SVM ve Random Forest için cinsiyet doğruluğu, F1, yaş MAE ve yaş grubu bazında hata değerleri raporlanmaktadır. Ancak mevcut model seçim dosyası `quick: true` göstermektedir.

**Risk:** Raporlanan metriklerle depoda bulunan model dosyalarının aynı eğitim koşusuna ait olduğu kanıtlanmadıkça sonuçların yeniden üretilebilirliği belirsizdir.

**Önerilen işlem:**

- Tam eğitim ve test değerlendirmesini yeniden çalıştırın.
- `outputs/results/classical_test_metrics.csv` ve tahmin dosyalarını saklayın.
- Metrik tablosuna model sürümü, test örnek sayısı ve hizalama koşulunu ekleyin.
- README ve akademik rapordaki değerleri bu çıktılardan güncelleyin.
- Eski sonuçlarla yeni sonuçları açıkça ayırın.

### AUD-11 — Bağımlılık ve ortam sürümleri yeniden üretilebilirlik için sabitlenmeli

**Önem derecesi:** Orta  
**İlgili dosyalar:** `requirements.txt`, `requirements-app.txt`

Projenin farklı bileşenleri OpenCV, NumPy, scikit-learn, Streamlit, DeepFace ve MediaPipe gibi paketlere bağlıdır. Bu paketlerin sürümleri değiştiğinde kurulum veya çalışma davranışı farklılaşabilir.

**Risk:** Başka bir bilgisayarda aynı komutlarla farklı bağımlılık sürümleri kurulabilir ve uyumsuzluk yaşanabilir.

**Önerilen işlem:**

- Test edilmiş Python sürümünü belirtin.
- Çalışan ortamdan sürüm sabitlenmiş bağımlılık listesi üretin.
- Temel, arayüz ve opsiyonel bağımlılıkları ayırın.
- DeepFace ve MediaPipe kurulumlarını ayrı ve açık biçimde belgeleyin.
- Temiz sanal ortamda kurulum testi yapın.

## 4. Olumlu Teknik Gözlemler

İncelemede aşağıdaki olumlu tasarım kararları da görülmüştür:

1. Eğitim betiğinde model seçimi train ve validation kümeleri üzerinden yapılmakta, nihai değerlendirme ayrı test betiğine bırakılmaktadır.
2. `StandardScaler` ve PCA, scikit-learn `Pipeline` içinde tanımlanmıştır. Böylece bu dönüşümlerin her eğitim katlamasında yalnızca ilgili eğitim verisinden öğrenilmesi sağlanır.
3. Eğitim kodunda rastgelelik tohumu kullanılmıştır.
4. `PROTOKOL.md`, normalizasyon istatistiklerinin yalnızca train kümesinden hesaplanması gerektiğini belirtmektedir.
5. `race` alanının model girdisi/hedefi olarak kullanılmaması, yalnızca metadata olarak tutulması açıkça belirtilmiştir.
6. Hizasız test örnekleri ayrı bir değerlendirme grubu olarak raporlanmaktadır.
7. Robustness arayüzünde etiketli test kümesi olmadan tahmin tutarlılığının doğruluk metriği olmadığı kullanıcıya açıklanmaktadır.
8. Yüz görüntülerinin kişisel veri niteliği ve demo kullanımının sınırları arayüzde belirtilmektedir.

Bu olumlu noktalar korunmalı ve testlerle desteklenmelidir.

## 5. Akademik Sonuçların Raporlanmasına İlişkin Kontroller

Nihai raporda aşağıdaki ölçütlerin açıkça belirtilmesi önerilir:

### 5.1 Cinsiyet sınıflandırması

- Accuracy
- Macro F1
- Precision ve recall
- Confusion matrix
- Her sınıf için örnek sayısı

### 5.2 Yaş tahmini

- MAE (yıl)
- RMSE (yıl)
- ±5 yıl içinde tahmin oranı
- Yaş gruplarına göre MAE ve örnek sayısı

### 5.3 Dayanıklılık deneyleri

- Her bozulma koşulundaki örnek sayısı
- Yüz tespit oranı
- Hizalama başarı oranı
- Etiketli veri kullanılıyorsa sınıflandırma/regresyon metrikleri
- Etiketli veri kullanılmıyorsa yalnızca tahmin değişimi/tutarlılığı olduğu açıklaması

### 5.4 Veri ayrımı

- Train/validation/test kayıtlarının kesişmediği doğrulanmalı.
- Aynı kişiye ait birden fazla görüntünün farklı bölümlere düşmesi ihtimali veri kümesinin kimlik yapısı elverdiği ölçüde araştırılmalı.
- Test kümesi model veya hiperparametre seçimi için kullanılmamalı.
- Veri eleme oranları yaş grubu ve diğer ilgili metadata kırılımlarında raporlanmalı.

## 6. Önceliklendirilmiş Düzeltme Planı

| Sıra | İşlem | Öncelik | Tamamlanma kanıtı |
|---:|---|---|---|
| 1 | Tam model eğitimini çalıştırma | Kritik | Eğitim logu ve `quick: false` model seçimi |
| 2 | Nihai test değerlendirmesini yeniden üretme | Kritik | Güncel test metrik CSV dosyaları |
| 3 | Eğitim ve uygulama ön işlemesini ortaklaştırma | Kritik | Aynı görsel için karşılaştırmalı test |
| 4 | Hizasız girişlerde klasik tahmini kontrol etme | Kritik | Hizalama başarısızken tahminin engellendiği test |
| 5 | README veri yükleyici örneğini düzeltme | Yüksek | Örneğin temiz ortamda çalışması |
| 6 | Import yapısını standartlaştırma | Yüksek | Modüllerin proje kökünden hatasız çağrılması |
| 7 | Bozuk görsel ve çoklu yüz testleri ekleme | Yüksek | Test çıktıları |
| 8 | Cinsiyet etiket eşlemesini doğrulama | Yüksek | Etiket kodu ve arayüz eşlemesi |
| 9 | Pilot karar belgesini güncelleme | Orta | Final pilot sonucu veya açık durum notu |
| 10 | Bağımlılık sürümlerini sabitleme | Orta | Sürüm listesi ve temiz kurulum kanıtı |
| 11 | Test raporunu ve deney çıktıları bağlantılarını ekleme | Orta | Güncel dokümantasyon |

## 7. Teslim Öncesi Test Planı

Aşağıdaki testler çalıştırılmalı ve sonuçları tarih, ortam ve komut bilgisiyle kaydedilmelidir. Bu rapor hazırlanırken testlerin çalıştırıldığı iddia edilmemektedir.

| Test | Beklenen sonuç |
|---|---|
| Temel bağımlılık kurulumu | Hata olmadan tamamlanması |
| Streamlit başlatma | Uygulamanın açılması |
| Geçerli tek yüz görseli | Yüz tespiti ve uygun hizalama |
| Bozuk görsel dosyası | Kontrollü hata mesajı |
| Yüz içermeyen görsel | Açıklayıcı “yüz bulunamadı” uyarısı |
| Birden fazla yüz | Belirsiz durumda güvenli biçimde tahminin engellenmesi |
| Göz hizalaması başarısız görüntü | Klasik modelin politika gereği tahmin yapmaması veya ayrı senaryo olarak işlenmesi |
| Tam eğitim | Model dosyalarının ve seçim metadata'sının oluşturulması |
| Test değerlendirmesi | Metrik ve tahmin dosyalarının oluşturulması |
| README komutları | Temiz ortamda dokümantasyona uygun çalışması |

## 8. Genel Denetim Sonucu

Statik inceleme sonucunda proje, veri hazırlama, klasik makine öğrenmesi, deneysel değerlendirme ve arayüz bileşenlerini bir araya getiren kapsamlı bir akademik çalışma niteliğindedir. Deney protokolünde train/validation/test ayrımının tanımlanması, özellik ölçekleme ve PCA'nın pipeline içinde kullanılması ve hizasız örneklerin ayrı raporlanması olumlu uygulamalardır.

Bununla birlikte, mevcut model seçim dosyasındaki `quick: true` bilgisi nedeniyle model sonuçlarının nihai eğitim koşuluyla ilişkilendirilmesi yeniden doğrulanmalıdır. Ayrıca eğitimdeki ön işleme ile uygulamadaki ön işleme arasında tespit edilen farklar, modelin gerçek kullanım koşullarındaki performansının ayrıca test edilmesini gerektirmektedir.

**Denetim kanaati:** Proje teslim edilebilir son sürüm olarak değerlendirilmeden önce Kritik önem dereceli AUD-01, AUD-02, AUD-03 ve AUD-10 bulgularının giderilmesi; Yüksek önem dereceli bulgular için de düzeltme veya gerekçeli kabul kararı verilmesi önerilir.

Bu rapor, belirtilen kaynak dosyaların statik incelemesine dayalıdır. Çalıştırma testleri ve bağımsız metrik doğrulaması tamamlandığında raporun test sonuçları ve kapanış durumlarıyla güncellenmesi gerekir.

---

## 9. Kaynak Dosyalar

- Proje deposu: https://github.com/UmutcanFindik/ostimproje-birlesik
- Uygulama: https://github.com/UmutcanFindik/ostimproje-birlesik/blob/main/app.py
- Veri yükleyici: https://github.com/UmutcanFindik/ostimproje-birlesik/blob/main/src/data_loader.py
- Entegrasyon: https://github.com/UmutcanFindik/ostimproje-birlesik/blob/main/src/integration.py
- Ön işleme: https://github.com/UmutcanFindik/ostimproje-birlesik/blob/main/src/preprocess.py
- Hizalama: https://github.com/UmutcanFindik/ostimproje-birlesik/blob/main/src/align.py
- Model eğitimi: https://github.com/UmutcanFindik/ostimproje-birlesik/blob/main/src/classical/train.py
- Model değerlendirme: https://github.com/UmutcanFindik/ostimproje-birlesik/blob/main/src/classical/evaluate.py
- Deney protokolü: https://github.com/UmutcanFindik/ostimproje-birlesik/blob/main/PROTOKOL.md
- Pilot kararları: https://github.com/UmutcanFindik/ostimproje-birlesik/blob/main/PILOT_KARAR.md