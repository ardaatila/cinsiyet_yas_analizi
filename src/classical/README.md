# Üye 2: Klasik ML (HOG/LBP + SVM / Random Forest)

Proje kökünden (`cinsiyet_yas_analizi/`) çalıştırılır. Önce Drive zip'leri açılmış olmalı.

    pip install -r src/classical/requirements.txt
    python -m src.classical.check_data          # veri ve tutarlılık kontrolü
    python -m src.classical.train --quick       # duman testi (rapora koyma)
    python -m src.classical.train               # tam ızgara (uzun sürebilir)
    python -m src.classical.evaluate            # test + bozulma
    python -m src.classical.template_matching   # şablon eşleştirme

## Yöntem (rapora yazılacaklar)
- Girdi: rgb128 önbelleği -> (CLAHE) -> gri; yalnızca `only_aligned=True`.
- HOG (9 yön, 8x8, 2x2): 8100. LBP (P=8, R=1, uniform, 8x8 hücre): 640.
- StandardScaler + PCA (en çok 200 bileşen), yalnızca train'e fit.
- Seçim val ile: cinsiyette macro-F1, yaşta MAE. Ablasyon: hog/lbp/hoglbp, CLAHE kapalı/açık.
- CLAHE `data_loader` ile aynı (LAB L kanalı, clip=2.0, 8x8).
- SVM olasılığı: train içinde 3 katlı sigmoid kalibrasyon.
- `gender_prob` = P(gender=1). `precision/recall/f1` pozitif sınıf 1 içindir.
- `classical_best`: cinsiyet ve yaş için val'de ayrı ayrı en iyi aile.
- `age_group_acc`: yaş tahmini config.py yaş gruplarına çevrilerek ölçülür (ayrı sınıflandırıcı yok).
- Hizasız test örnekleri ayrı deneydir (`deney=ayri_hizasiz`).
- `deney=benchmark_subset`: PROTOKOL.md md.2; tahmin süresi de bu görüntülerde ölçülür.
- Robust: `robust_subset.csv` içinden test ∩ aligned; N tabloda yazar.
- `race` hiç kullanılmaz.
- Süre/RAM: `src/bench.py` (StageTimer, PeakMem, save_run) → `outputs/benchmarks/`.
