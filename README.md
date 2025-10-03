# Heart Disease Prediction using Machine Learning

Proyek ini bertujuan untuk memprediksi **penyakit jantung** berdasarkan data klinis pasien dengan menggunakan beberapa algoritma **Machine Learning**:  
- **XGBoost**  
- **Gradient Boosting**  
- **Random Forest**

Dataset yang digunakan berasal dari **UCI Machine Learning Repository** (Heart Disease Dataset).

## Dataset
- **Jumlah baris:** 303
- **Jumlah fitur:** 13 + target
- **Target:**  
  - `1` = Ada penyakit jantung  
  - `0` = Tidak ada penyakit jantung  


## Model yang Digunakan
1. **XGBoost**
   - Optimasi dengan `GridSearchCV`
   - Parameter penting: `n_estimators`, `max_depth`, `learning_rate`, `subsample`

2. **Gradient Boosting**
   - Optimasi dengan `GridSearchCV`
   - Parameter penting: `n_estimators`, `max_depth`, `learning_rate`

3. **Random Forest**
   - Optimasi dengan `GridSearchCV`
   - Parameter penting: `n_estimators`, `max_depth`, `min_samples_split`, `max_features`

---

## Hasil Perbandingan Model
| Model              | Accuracy | Precision | Recall | F1-Score | AUC  |
|--------------------|----------|-----------|--------|----------|------|
| XGBoost            | 0.98     | 0.98      | 0.98   | 0.97     | 0.99 |
| Gradient Boosting  | 0.99     | 1.0       | 0.98   | 0.99     | 0.99 |
| Random Forest      | 0.98     | 0.98      | 0.98   | 0.98     | 1.0    |


## Visualisasi

### ROC Curve
![ROC Curve](images/roc_curve.png)

### Feature Importance
**XGBoost**
![Feature Importance XGBoost](images/feature_importance_xgb.png)

**Gradient Boosting**
![Feature Importance Gradient Boosting](images/feature_importance_gb.png)

**Random Forest**
![Feature Importance Random Forest](images/feature_importance_rf.png)

# Kesimpulan
Berdasarkan hasil feature importances ini menunjukkan bahwa fitur yang paling berpengaruh dalam prediksi penyakit jantung adalah cp (chest pain type).
Hal ini masuk akal secara medis, karena tipe nyeri dada memang menjadi indikator utama dalam diagnosis penyakit jantung.

## 🚀 Cara Menjalankan

### 1. Clone repository
```bash
git clone https://github.com/USERNAME/heart-disease-ml.git
cd heart-disease-ml
