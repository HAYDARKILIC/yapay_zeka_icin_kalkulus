# YAPAY ZEKA İÇİN KALKÜLÜS

**Modern makine öğrenmesinin üzerine kurulduğu kalkülüs — sıfırdan, saf NumPy ile inşa edildi ve sonra ona bağlı olan modele bağlandı.**

Diferansiyel, çok değişkenli, matris, vektör ve varyasyonel kalkülüsü ilk ilkelerden yeniden kuran, araştırma seviyesinde 8 haftalık bir masterclass. Kendi otomatik türev motorumuzu yazana kadar (üstelik iki kez — hem ileri hem ters mod) hazır autograd kütüphanesi yok. Her teorem analitik gerçeğe ya da ikinci bağımsız bir yönteme karşı hesaplamalı olarak doğrulanır. Tüm notebook'lar baştan sona çalıştırılmıştır.

> İngilizce sürüm: [`calculus_for_ai`](https://github.com/HAYDARKILIC/calculus_for_ai)
> Kardeş kurslar: [`makine_ogrenmesi_icin_lineer_cebir`](https://github.com/HAYDARKILIC/makine_ogrenmesi_icin_lineer_cebir) · [`sayisal_yontemler`](https://github.com/HAYDARKILIC/sayisal_yontemler) · [`diferansiyel_denklemler`](https://github.com/HAYDARKILIC/diferansiyel_denklemler) · [`optimization_methods`](https://github.com/HAYDARKILIC/optimization_methods)

---

## Hakkında

Bu repo, makine öğrenmesinin gerçekten üzerine kurulduğu kalkülüs üzerine eksiksiz, kendi kendine yeten bir kurstur — bir başvuru kaynağı değil, bir inşa günlüğü. Sekiz hafta boyunca türevlemenin her katmanını sıfırdan yeniden kurar: limitin ε–δ tanımıyla başlar, kayan-nokta aritmetiğinin ders kitabı türevini nerede yendiğini açığa çıkarır ve ardından bunun etrafından dolaşmanın yolunu mühendislikle çözer — sonlu-fark şablonları, kompleks-adım hilesi ve nihayet sıfırdan yazılmış bir çift otomatik türev motoru (ileri-mod dual sayılar ve ters-mod geri yayılım). Oradan kurs, kayıp manzaralarını, katman gradyanlarını, difüzyon modellerini ve Neural ODE'leri yöneten çok değişkenli, matris, vektör ve varyasyonel kalkülüse tırmanır.

Yol gösterici inanç şudur: Bir türevi, üç bağımsız yolla hesaplayıp hepsinin uyuştuğunu görene kadar anlamış sayılmazsınız. Bu notebook'lardaki her sonuç çapraz doğrulanır — analitik formül, sayısal tahmin ve kendi otomatik türevimiz karşı karşıya getirilir — böylece hiçbir şey körü körüne kabul edilmez. Ardındaki makineyi inşa etmeden hiçbir üst-düzey autograd çağrısı yoktur; tek bağımlılık matematik için NumPy ve görseller için Matplotlib'dir.

Bu kurs, her gün `loss.backward()` kullanan ve tam olarak ne yaptığını bilmek isteyen mühendisler ve araştırmacılar için; ve kalkülüsü durağan ispatlar yerine çalışan kod üzerinden öğrenmek isteyen öğrenciler için yazılmıştır. Tüm notebook'lar, çıktıları ve grafikleri yerinde olacak şekilde baştan sona çalıştırılmış halde gelir; böylece repo, tek bir hücreyi bile çalıştırmadan önce dahi okunabilir bir eser işlevi görür.

---

## Felsefe

Çoğu kalkülüs dersi "işte türev" deyip durur. Bu ders, her ML mühendisinin er ya da geç çarptığı bir sonraki soruyu sorar: *türev gerçekte nasıl, hangi hassasiyette ve hangi maliyetle hesaplanır?* Bu tek iplik — ε–δ limitlerinden, sonlu farkların felaket-sadeleşme duvarından, dual sayılara ve nihayet geri yayılıma — kursun belkemiğidir. 4. haftaya gelindiğinde `loss.backward()`'ün ardındaki motoru ~80 satırda yazmış olacaksınız. 8. haftada tüm fonksiyonlar üzerinde optimizasyon yapacak ve Neural ODE'leri eğiten eşlenik yöntemin, kılık değiştirmiş varyasyon hesabından başka bir şey olmadığını göreceksiniz.

**Temel kurallar**
- Kendimiz inşa edene kadar üst-düzey autograd (PyTorch/JAX grad) yok.
- Saf matematik + NumPy. Matplotlib yalnızca görselleştirme için.
- Her gradyan çapraz kontrol edilir: analitik ↔ sayısal ↔ kendi-otomatik-türevimiz.

---

## Müfredat

| Hafta | Notebook | Çekirdek inşa | Doğrulandığı referans |
|-------|----------|---------------|------------------------|
| 1 | `01_limitler_süreklilik_epsilon_delta` | ε–δ limit belgeleyici; sonlu-fark hata U-eğrisi | analitik limitler, √(ε_mach) optimal adım |
| 2 | `02_sonlu_fark_kompleks_adim` | Taylor-türetimli şablonlar; **kompleks-adım** türevi; Richardson ekstrapolasyonu | makine-hassasiyetli türevler, sadeleşme yok |
| 3 | `03_ileri_mod_dual_sayilar` | Dual-sayı cebriyle **ileri-mod otomatik türev**; tohumlanmış Jacobian'lar | analitik Jacobian'lar 0.0e+00'a |
| 4 | `04_ters_mod_geri_yayilim` | **Ters-mod otomatik türev** (geri yayılım) + sıfırdan eğitilmiş MLP | sayısal gradyan kontrolü |
| 5 | `05_cok_degiskenli_gradyan_jacobian_hessian` | Gradyan alanları, Jacobian determinantları, Hessian özdeğer sınıflandırması, koşullanma | analitik operatörler, GD zigzag teorisi |
| 6 | `06_matris_kalkulusu` | Düzen konvansiyonları; ∂(xᵀAx), ∂‖Wx−y‖², ∂lndet, ∂tr; bir doğrusal katmanın geri geçişi | girdi-başına sonlu farklar |
| 7 | `07_vektor_kalkulusu_pde_operatorleri` | Izgarada grad/div/rot/Laplacian; diverjans teoremi; **difüzyon** ve skor alanları | kapalı-form alanlar, akı = ∫div |
| 8 | `08_varyasyon_hesabi` | Birinci varyasyondan Euler–Lagrange; geodezikler; **ELBO**; optimal kontrol → eşlenik | analitik minimize ediciler |

Her notebook aynı yayı izler: **titiz türetim → sıfırdan uygulama → sayısal doğrulama → alıştırmalar**.

---

## Kurs sonunda ne inşa etmiş olacaksınız

1. Limitlerin sayısal bir kavramı ve kayan noktanın saf kalkülüsü nerede yendiğinin ölçümü.
2. Kompleks-adım hilesiyle taçlanan sayısal-türev şemalarının tüm yelpazesi (`h = 1e-200` ile makine hassasiyetinde türevler).
3. Dual sayıların cebri olarak **ileri-mod otomatik türev**.
4. **Ters-mod otomatik türev** — ve tamamen onunla eğitilmiş bir sinir ağı.
5. Hessian-tabanlı eğrilik analizi ve optimizatörlerin neden zorlandığına dair koşullanma teorisi.
6. Her sinir ağı katmanının geri geçişinin ardındaki matris-kalkülüs özdeşlikleri.
7. Laplacian'ı difüzyon modellerine ve skor eşlemeye bağlayan vektör-kalkülüs operatörleri.
8. Varyasyon hesabı: fonksiyonlar üzerinde optimizasyon, ELBO ve Neural ODE'lere giden köprü.

---

## Hızlı başlangıç

```bash
git clone https://github.com/HAYDARKILIC/yapay_zeka_icin_kalkulus.git
cd yapay_zeka_icin_kalkulus
pip install -r requirements.txt
jupyter lab        # notebooks/ klasörünü açıp baştan sona çalıştırın
```

`src/autograd_mini` paketi, 3–4. haftalarda inşa edilen, sonraki notebook'larda yeniden kullanılabilen ileri- ve ters-mod motorlarını içerir:

```python
from autograd_mini import Value, Dual          # ters- ve ileri-mod skalerler
```

---

## Depo düzeni

```
yapay_zeka_icin_kalkulus/
├── notebooks/      # 8 tamamen çalıştırılmış ders notebook'u
├── src/
│   └── autograd_mini/   # yeniden kullanılabilir dual-sayı ve ters-mod motorları
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Lisans

MIT. Bkz. [`LICENSE`](LICENSE).
