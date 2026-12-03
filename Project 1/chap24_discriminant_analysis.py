"""
Part II - Chap 24: Discriminant Analysis for Making a Diagnosis (45 pasien)
Tujuan : memprediksi jenis sepsis (kelompok 1-3, urutan: urosepsis, sepsis saluran
         empedu, sepsis saluran napas) dari 10 hasil laboratorium.
Data   : discriminantanalysis.sav  (atau .csv)
Install: pip install pandas pyreadstat scikit-learn scipy matplotlib
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import LeaveOneOut, cross_val_predict

#1. BACA DATA 
df = pd.read_csv("discriminantanalysis.csv", index_col=0).dropna() #Alternatif CSV: df = pd.read_csv("discriminantanalysis.csv")
X = df.drop(columns="diagnosisgroup")      #X = 10 variabel lab (input)
y = df["diagnosisgroup"].astype(int)       #y = jenis sepsis (jawaban)
print("Jumlah pasien:", len(df))
print(y.value_counts().sort_index().rename("pasien per kelompok"), "\n")

#2. LATIH MODEL
lda = LinearDiscriminantAnalysis()
lda.fit(X, y)
Z = lda.transform(X)                       #skor 2 fungsi diskriminan

#3. UJI SIGNIFIKANSI (Wilks' Lambda, seperti SPSS) 
g, p, n = y.nunique(), X.shape[1], len(X)
mu = X.mean().values
Sw = sum(((X[y == k] - X[y == k].mean()).values.T @ (X[y == k] - X[y == k].mean()).values) for k in lda.classes_)
Sb = sum((y == k).sum() * np.outer(X[y == k].mean().values - mu, X[y == k].mean().values - mu) for k in lda.classes_)
eig = np.sort(np.linalg.eigvals(np.linalg.solve(Sw, Sb)).real)[::-1][:g - 1]
for nama, lam_vals, df_ in [("Fungsi 1 sampai 2", eig, p * (g - 1)), ("Fungsi 2", eig[1:], (p - 1) * (g - 2))]:
    lam = np.prod(1 / (1 + lam_vals))
    chi = -(n - 1 - (p + g) / 2) * np.log(lam) if nama == "Fungsi 1 sampai 2" else -(n - 1 - (p + g) / 2) * np.log(lam)
    print(f"Wilks' Lambda {nama}: {lam:.3f} | chi2 = {chi:.2f} | df = {df_} | p = {chi2.sf(chi, df_):.3f}")

#4. STRUCTURE MATRIX (korelasi variabel dgn fungsi, within-group) 
Xc = X - X.groupby(y).transform("mean")
Zc = pd.DataFrame(Z, index=X.index) - pd.DataFrame(Z, index=X.index).groupby(y).transform("mean")
struct = pd.DataFrame({f"Fungsi {j+1}": [np.corrcoef(Xc[c], Zc[j])[0, 1] for c in X.columns] for j in range(2)}, index=X.columns)
print("\nStructure matrix (tanda +/- bisa terbalik dibanding SPSS):")
print(struct.round(3).reindex(struct.abs().max(axis=1).sort_values(ascending=False).index), "\n")

#5. EVALUASI KLASIFIKASI 
pred = lda.predict(X)
print("Akurasi (data latih):", round(accuracy_score(y, pred) * 100, 1), "%")
print("Confusion matrix (baris = sebenarnya, kolom = prediksi):")
print(pd.DataFrame(confusion_matrix(y, pred), index=lda.classes_, columns=lda.classes_))
pred_cv = cross_val_predict(LinearDiscriminantAnalysis(), X, y, cv=LeaveOneOut())
print("Akurasi (leave-one-out):", round(accuracy_score(y, pred_cv) * 100, 1), "%\n")

#6. PREDIKSI 5 PASIEN BARU (data dari buku) 
baru = pd.DataFrame([
    [1049, 466, 301, 268, 59.8, 213, -2, 109, 121, 42],
    [383, 230, 154, 120, 31.8, 261, 13, 80, 58, 30],
    [9, 9, 31, 204, 34.8, 222, 10, 60, 57, 34],
    [438, 391, 479, 127, 31.8, 372, 9, 69, 56, 33],
    [481, 348, 478, 139, 21.8, 329, 15, 49, 47, 32]], columns=X.columns)
hasil = pd.DataFrame(lda.predict_proba(baru), columns=[f"P(kelompok {c})" for c in lda.classes_]).round(3)
hasil.insert(0, "prediksi", lda.predict(baru))
print("Prediksi 5 pasien baru:\n", hasil, "\n")
lda_sama = LinearDiscriminantAnalysis(priors=[1/3, 1/3, 1/3]).fit(X, y)
print("Prediksi (prior sama rata, seperti SPSS):", [int(v) for v in lda_sama.predict(baru)])

#7. GRAFIK 
plt.figure(figsize=(6, 5))
for k, c in zip(lda.classes_, ["tab:blue", "tab:orange", "tab:green"]):
    plt.scatter(Z[y == k, 0], Z[y == k, 1], label=f"Kelompok {k}", color=c)
plt.xlabel("Fungsi diskriminan 1"); plt.ylabel("Fungsi diskriminan 2")
plt.title("Discriminant Analysis - 45 pasien sepsis"); plt.legend(); plt.tight_layout()
plt.savefig("chap24_discriminant_plot.png", dpi=150)
print("Grafik disimpan: chap24_discriminant_plot.png")