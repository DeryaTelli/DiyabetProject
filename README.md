# DiyabetProject

**[English](#english) | [Türkçe](#türkçe)**

---

## English

Code and results for the paper **"Imbalance Correction Widens Age and Income Error Gaps in Diabetes Risk Prediction"** (Derya Telli, Rabia Yolcu, Mihriban Şükrieva; Department of Artificial Intelligence Engineering, Karabük University).

The project compares logistic regression (LR) and random forest (RF) models on the CDC Diabetes Health Indicators data under four preprocessing scenarios (baseline, SMOTE, ANOVA F-test feature selection, and both). It examines two questions:

1. How much do performance estimates change when SMOTE and feature selection are applied in a leakage-prone way instead of inside a pipeline?
2. How do correctly applied SMOTE and feature selection change false negative and false positive rates across sex, age, and income groups?

### Data

- Source: [CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators), UCI Machine Learning Repository (ID 891).
- 253,680 records, 21 features, no missing values. Target: `Diabetes_binary` (0 = no diabetes, 1 = prediabetes or diabetes; positive rate 13.9%).
- According to the [original Kaggle release](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset), the records were cleaned from the 2015 BRFSS survey.
- `main.py` downloads the data with `ucimlrepo` and saves it as `data/diabetes.csv`. A copy is already included in `data/`.

### Installation

Tested with Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Running the experiments

Run all scripts from the repository root, in this order. Later scripts read the files written by earlier ones.

```bash
python main.py                        # downloads the data, first SMOTE and subgroup experiments
python random_forest.py               # RF scenarios, 5-fold cross-validation
python cross_validation.py            # LR scenarios, 5-fold cross-validation
python data_leakage.py                # SMOTE leakage experiment
python feature_leakage.py             # feature selection leakage experiment
python income_scenario_comparison.py  # subgroup error rates and EOD for all scenarios
python hyperparameter_tuning.py       # randomized search for the final models
python final_evaluation.py            # trains the final models, saves them to models/
python final_fairness.py              # fairness metrics of the final models
python error_rate_analysis.py         # FNR / FPR of the final models
python income_analysis.py             # income group analysis of the final models
python bootstrap_analysis.py          # bootstrap confidence intervals (2,000 repetitions)
python generate_report.py             # summary tables for the paper
python figures/flowchart.py           # Figure 1
python figures/paper_figures.py       # Figures 2 and 3
```

`models/` is not stored in the repository; `final_evaluation.py` creates it. All results are written to `results/`; the figures of the paper are written to `figures/output/` in English (`_en`) and Turkish (`_tr`).

### Where the paper's tables and figures come from

| Paper | Script | Output |
|---|---|---|
| Table I (subgroups in the test set) | `income_scenario_comparison.py` | `results/all_subgroup_scenario_comparison.csv` (`N`, `Positive_Count`) |
| Table II (cross-validation results) | `cross_validation.py`, `random_forest.py`, `generate_report.py` | `results/paper_table_cv.csv` |
| Table III (leakage scenarios) | `data_leakage.py`, `feature_leakage.py` | `results/data_leakage_comparison.csv`, `results/feature_leakage_comparison.csv` |
| Table IV (EOD by scenario) | `income_scenario_comparison.py` | `results/all_subgroup_scenario_comparison.csv` |
| Table V (optimized final models) | `hyperparameter_tuning.py`, `final_evaluation.py`, `final_fairness.py`, `bootstrap_analysis.py` | `results/final_test_results.csv`, `results/final_fairness_metrics.csv`, `results/bootstrap_*.csv` |
| Figure 1 (workflows) | `figures/flowchart.py` | `figures/output/fig1_flowchart_*.png` |
| Figure 2 (FNR / FPR by group) | `figures/paper_figures.py` | `figures/output/fig2_subgroups_*.png` |
| Figure 3 (ROC curves) | `figures/paper_figures.py` | `figures/output/fig3_roc_*.png` |

### Reproducibility notes

- All splits use `random_state = 42` with an 80% / 20% stratified train-test split.
- Every preprocessing step (scaling, feature selection, SMOTE) is defined inside an `imblearn` `Pipeline`, so it is fitted on the training data only. The leakage experiments deliberately break this rule for comparison.
- The files in `results/` are the ones the paper reports. Re-running the scripts reproduces the logistic regression results exactly. Random forest results can differ slightly between machines and library builds; in our re-run, for example, the age EOD of the final RF was 0.525 instead of 0.516. The overall conclusions do not change.
- On macOS, `main.py` may stop with `CERTIFICATE_VERIFY_FAILED` while downloading the data. Run *Install Certificates.command* in the Python folder under Applications, or skip `main.py`, since `data/diabetes.csv` is already included.

### Citation

> D. Telli, R. Yolcu, and M. Şükrieva, "Imbalance Correction Widens Age and Income Error Gaps in Diabetes Risk Prediction," Karabük University, 2026.

### License

This project is released under the MIT License. Anyone may use, copy, modify, and share the code, provided that the copyright notice is kept. The full text is in the [LICENSE](LICENSE) file.

---

## Türkçe

**"Dengesizlik Düzeltmesi, Diyabet Risk Tahmininde Yaş ve Gelir Grupları Arasındaki Hata Farkını Büyütüyor"** başlıklı makalenin kodu ve sonuçları (Derya Telli, Rabia Yolcu, Mihriban Şükrieva; Yapay Zekâ Mühendisliği Bölümü, Karabük Üniversitesi).

Proje, CDC Diabetes Health Indicators verisinde lojistik regresyon (LR) ve rastgele orman (RF) modellerini dört ön işleme senaryosunda (temel, SMOTE, ANOVA F-testi ile özellik seçimi ve ikisi birlikte) karşılaştırır. İki soruyu inceler:

1. SMOTE ve özellik seçimi pipeline yerine sızıntıya açık biçimde uygulandığında performans tahminleri ne kadar değişir?
2. Doğru uygulanan SMOTE ve özellik seçimi cinsiyet, yaş ve gelir gruplarında yanlış negatif ve yanlış pozitif oranlarını nasıl değiştirir?

### Veri

- Kaynak: UCI Machine Learning Repository'deki [CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators) veri seti (ID 891).
- 253.680 kayıt, 21 özellik, eksik değer yok. Hedef: `Diabetes_binary` (0 = diyabet yok, 1 = prediyabet veya diyabet; pozitif oran %13,9).
- [Kaggle'daki özgün sürüme](https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset) göre kayıtlar 2015 BRFSS anketinden temizlenerek oluşturulmuştur.
- `main.py` veriyi `ucimlrepo` ile indirip `data/diabetes.csv` olarak kaydeder. Verinin bir kopyası `data/` klasöründe zaten bulunmaktadır.

### Kurulum

Python 3.14 ile test edilmiştir.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Deneylerin çalıştırılması

Betikler depo kök klasöründen ve aşağıdaki sırayla çalıştırılmalıdır; sonraki betikler öncekilerin ürettiği dosyaları okur.

```bash
python main.py                        # veriyi indirir, ilk SMOTE ve alt grup deneyleri
python random_forest.py               # RF senaryoları, 5 katlı çapraz doğrulama
python cross_validation.py            # LR senaryoları, 5 katlı çapraz doğrulama
python data_leakage.py                # SMOTE sızıntısı deneyi
python feature_leakage.py             # özellik seçimi sızıntısı deneyi
python income_scenario_comparison.py  # tüm senaryolar için alt grup hata oranları ve EOD
python hyperparameter_tuning.py       # final modeller için rastgele arama
python final_evaluation.py            # final modelleri eğitir, models/ klasörüne kaydeder
python final_fairness.py              # final modellerin adalet metrikleri
python error_rate_analysis.py         # final modellerin FNR / FPR değerleri
python income_analysis.py             # final modellerin gelir grubu analizi
python bootstrap_analysis.py          # bootstrap güven aralıkları (2.000 tekrar)
python generate_report.py             # makale için özet tablolar
python figures/flowchart.py           # Şekil 1
python figures/paper_figures.py       # Şekil 2 ve 3
```

`models/` klasörü depoda tutulmaz, `final_evaluation.py` tarafından oluşturulur. Tüm sonuçlar `results/` klasörüne, makale şekilleri ise İngilizce (`_en`) ve Türkçe (`_tr`) olarak `figures/output/` klasörüne yazılır.

### Makaledeki tablo ve şekillerin kaynağı

| Makale | Betik | Çıktı |
|---|---|---|
| Tablo I (test kümesinde alt gruplar) | `income_scenario_comparison.py` | `results/all_subgroup_scenario_comparison.csv` (`N`, `Positive_Count`) |
| Tablo II (çapraz doğrulama sonuçları) | `cross_validation.py`, `random_forest.py`, `generate_report.py` | `results/paper_table_cv.csv` |
| Tablo III (sızıntı senaryoları) | `data_leakage.py`, `feature_leakage.py` | `results/data_leakage_comparison.csv`, `results/feature_leakage_comparison.csv` |
| Tablo IV (senaryolara göre EOD) | `income_scenario_comparison.py` | `results/all_subgroup_scenario_comparison.csv` |
| Tablo V (optimize edilmiş final modeller) | `hyperparameter_tuning.py`, `final_evaluation.py`, `final_fairness.py`, `bootstrap_analysis.py` | `results/final_test_results.csv`, `results/final_fairness_metrics.csv`, `results/bootstrap_*.csv` |
| Şekil 1 (iş akışları) | `figures/flowchart.py` | `figures/output/fig1_flowchart_*.png` |
| Şekil 2 (gruplara göre FNR / FPR) | `figures/paper_figures.py` | `figures/output/fig2_subgroups_*.png` |
| Şekil 3 (ROC eğrileri) | `figures/paper_figures.py` | `figures/output/fig3_roc_*.png` |

### Tekrarlanabilirlik notları

- Tüm bölmelerde `random_state = 42` ile %80 / %20 tabakalı eğitim-test bölmesi kullanılır.
- Tüm ön işleme adımları (ölçekleme, özellik seçimi, SMOTE) `imblearn` `Pipeline` içinde tanımlanır ve yalnızca eğitim verisine uyarlanır. Sızıntı deneyleri karşılaştırma amacıyla bu kuralı bilerek bozar.
- Makalede raporlanan değerler `results/` klasöründeki dosyalardır. Betikler yeniden çalıştırıldığında lojistik regresyon sonuçları birebir aynı çıkar. Rastgele orman sonuçları ise bilgisayara ve kütüphane derlemesine göre az da olsa değişebilir; örneğin bizim yeniden çalıştırmamızda final RF modelinin yaş EOD değeri 0,516 yerine 0,525 çıkmıştır. Genel sonuçlar değişmez.
- macOS'ta `main.py` veriyi indirirken `CERTIFICATE_VERIFY_FAILED` hatasıyla durabilir. Bu durumda Uygulamalar altındaki Python klasöründe *Install Certificates.command* çalıştırılabilir ya da `data/diabetes.csv` depoda bulunduğu için `main.py` atlanabilir.

### Atıf

> D. Telli, R. Yolcu ve M. Şükrieva, "Dengesizlik Düzeltmesi, Diyabet Risk Tahmininde Yaş ve Gelir Grupları Arasındaki Hata Farkını Büyütüyor," Karabük Üniversitesi, 2026.

### Lisans

Bu proje MIT Lisansı ile yayımlanmıştır. Telif hakkı bildirimi korunduğu sürece kod herkes tarafından kullanılabilir, kopyalanabilir, değiştirilebilir ve paylaşılabilir. Lisansın tam metni [LICENSE](LICENSE) dosyasındadır.
