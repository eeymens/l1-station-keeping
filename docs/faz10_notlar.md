# Faz 10 notları: halo yörüngesi, navigasyon hatası, Dünya–Ay

Faz 9'u okumadıysan önce `docs/faz9_notlar.md`'ye bak. Bu not onun devamı.

Faz 1–9'un hepsi **düzlemseldi**, **noktanın kendisini** tutuyordu ve **tek bir
navigasyon hatasıyla** (1 km, 1 mm/s) çalışıyordu. Jürinin ve hakemin ilk soracağı
üç şey bunlar:

1. "Gerçek görevler noktayı değil, **halo yörüngesini** tutuyor. Orada da aynı mı?"
2. "Navigasyon hatası daha büyük ya da daha küçük olsa ne olur? Klasik tarafa
   **Kalman filtresi** verseydin?"
3. "Bu sadece Güneş–Dünya'ya mı özel? **Dünya–Ay** sisteminde (Ay programımızın
   ileride kullanabileceği L1/L2) çalışır mı?"

Faz 10 bu üçünü ölçüyor. Kısa cevap: **Faz 1–9'daki tablo üçünde de aynı, ama
PÖ'nün üstünlüğü dar.** PÖ yalnızca **filtresiz** (ham veriyle çalışan) klasikleri
geçiyor: Dünya–Ay'da ve SRP'li halo'da, tutmada, varsayılan navigasyon hatasına
kadar. SRP'siz halo'da tek başına ham LQR bile tüm ham ajanları domine ediyor
(4,0–12,2 kat; "Floquet istisnası" diye bir şey yok). 10× navigasyon hatasında ham
LQR DR-PPO'nun 5/5'ini domine ediyor (3×'te 1/5). Kalman filtreli klasik her yerde
kazanıyor.

---

## Ne yazıldı (kod)

| Dosya | Ne yapıyor |
| --- | --- |
| `src/cr3bp/spatial.py` | 3B simülatör. Her μ ve birim sistemi (Güneş–Dünya, Dünya–Ay), her referans (nokta ya da periyodik yörünge). Hata modeli ve yakıt hesabı Faz 3–9'la aynı. Düzlemde eski simülatörü 1e-16 hassasiyetle tekrar üretiyor (test var). |
| `src/cr3bp/halo.py` | Halo yörüngesi: Richardson (1980) 3. derece tahmini + diferansiyel düzeltme (Howell 1984). Periyodik doğrusallaştırma, monodromi matrisi, Floquet çarpanları. |
| `src/cr3bp/control/periodic.py` | Periyodik LQR, Floquet kontrolcüsü, EKF, LQG / Bias-LQG / Floquet-EKF. |
| `src/cr3bp/tasks.py` | Üç görev: `halo-se-l1`, `point-em-l1`, `point-em-l2`. |
| `src/cr3bp/envs/spatial_env.py` | 3B PPO ortamı (ham veri, EKF kestirimi ya da Bias-LQG filtresi + bias kestirimi = `ekf_bias`). |
| `scripts/26` | 3B PPO eğitimi (35 ajan CI'da eğitildi: `.github/workflows/train-phase10.yml`). |
| `scripts/27` | Klasik tasarım taramaları. |
| `scripts/28` | Navigasyon hatası taraması (düzlemsel L1, k = 1). |
| `scripts/29` | Ajanlar vs. klasik cephe (test tohumları, taze tohumlar, dışmerkezlik). |

## Halo yörüngesi

- Kuzey L1 halosu, max |z| = 120.000 km. Periyot **177,9 gün**, y yarı genişliği
  **665.385 km**, x yarı genişliği **207.463 km**. SOHO'nun A_y'si ~670.000 km
  (makaledeki görev tablosu). Jüriye "SOHO tipi bir halo" diyebilirsin.
- Kararsız Floquet çarpanı **1735**, yani bir hata **23,8 günde** e katına çıkıyor
  (noktada 23,0 gündü). Halo da nokta kadar kararsız.

### Klasik kontrolcüler (ne olduklarını bil, jüri sorar)

- **Periyodik LQR:** Yörünge boyunca doğrusallaştırma her gün farklı, bu yüzden
  kazanç da her gün farklı (periyodik). Riccati denklemi geriye doğru, yakınsayana
  kadar tekrarlanıyor.
- **Floquet kontrolcüsü:** Halo istasyon tutmada **klasik yöntem** (Simó vd.
  1987). 6 moddan sadece 1'i kararsız; sadece onu iptal ediyorsun, gerisini
  serbest bırakıyorsun. Çok ucuz, ama uydu nominal yörüngeden kayıyor (komşu
  yarı-periyodik yörüngelere). Bizim parametrelemede ölü bandın dışında kararsız
  koordinat bir adımda γ katına indiriliyor: γ = 0 klasik "sıfırla", γ > 0'da
  koordinat bant kenarında kalıyor ve kontrolcü neredeyse her adım itiyor, maliyet
  bantla artıyor.
- **EKF / LQG:** Ölçüm gürültüsünü süzen genişletilmiş Kalman filtresi + LQR.
  Faz 1–9'da "LQG'yi uçurmadık" diye bir sınırlılık yazıyordu; artık uçtu.
- **Bias-LQG:** Filtre sabit bir kuvveti (SRP) de kestirip iptal ediyor. Faz 7'deki
  Bias-LQR'nin 3B karşılığı.

### Sonuçlar (tutma, test tohumları)

- **Filtre çok şey değiştiriyor:** 0,6 km içinde ham LQR yılda 0,092 m/s, LQG
  0,067 m/s harcıyor.
- **CR3BP (SRP yok):** Ajanlar klasik zarfın **11–29 katı** (ham) ve **8–20 katı**
  (EKF'li) yakıt harcıyor. Hepsi domine ediliyor. Floquet-EKF 3,4 km'de yılda
  0,011 m/s ile çok ucuz.
- **SRP ile:** Herkes sabit itmeyi ödüyor, oran **1,07–1,13** (ham), **1,10–1,21**
  (EKF). Bias-LQG 0,7 km'de **yılda 1,91 m/s**. Bu sayı, SRP'yi bir yıl iptal
  etmenin maliyeti: a_SRP × 1 yıl ≈ 1,9 m/s. SOHO ile karşılaştırma **yapma**:
  SOHO'nun yörüngesi SRP'yi şekline katıyor, iptal etmiyor. Bu ortak taban k = 1
  oranlarını 1'e doğru sıkıştırıyor.
- **Filtresiz ailelere karşı:** SRP'li halo'da 5 ham ajanın 3'ü filtresiz
  klasiklerin (LQR, Floquet) **0,28–0,53 katı** yakıt harcıyor; diğer 2'si tüm
  filtresiz tasarımlardan daha doğru (oranları yok, domine de edilmiyorlar). Ama
  ham klasik ailelerde kuvvet kestirimcisi yok. Faz 7'deki "LQR SRP altında
  bozulur" sonucunun 3B hali. **Toparlanmada** ise filtresiz aileler 5/5 domine
  ediyor.
- **SRP'siz:** Tek başına ham LQR bile 5 ham ajanın 5'ini domine ediyor (4,0–12,2
  kat).

### Dürüstçe söylemen gereken iki şey

1. **Halo ajanları erken kontrol noktaları.** 15 halo ajanının 11'i 500 bin
   adımda ya da öncesinde seçildi. Sebep "yakınsamamış" olmaları değil: seçim
   skoru mesafeyi ödülden daha az ağırlıklandırıyor; eğitim sürdükçe ajan daha
   doğru ama daha pahalı oluyor, erken nokta cephenin başka bir noktası. Son
   (3M) kontrol noktalarını da uçurduk (`experiments/phase10_final.csv`): daha
   doğru, daha pahalı, zarfa yaklaşmıyor (ham, SRP'siz 24–31 kat). İstisna
   SRP'li BEKF: 5 son noktanın 5'i de tüm klasiklerden doğru, domine edilmiyor.

### Denetim sonrası eklenenler (Ö1)

- EKF'li ajanların filtresinde sabit kuvvet durumu yok; SRP altında kestirim
  yanlı (ortalama mesafeleri bu yüzden büyük). Bias-LQG'nin filtresini ve
  kuvvet kestirimini gören 5 yeni ajan (BEKF, `--obs ekf_bias`) CI'da eğitildi:
  SRP'siz zarfın 1,6–3,5 katı (EKF'liler 7,8–20), SRP ile 3'ü 1,02–1,04 kat,
  2'si tüm klasiklerden doğru ve domine edilmiyor (taze tohumlarda da).
- CI'da torch 2.15.0 ile yeniden eğitilen 10 halo koşusunun 5'i eski eğitim
  loglarını birebir tekrarladı, 5'i ilk değerlendirmeden itibaren ayrıştı
  (farklı runner donanımı). Yani `_final` dosyalarının yarısı aynı koşunun
  devamı, yarısı aynı ayarlarla yeniden koşu.
2. **Dışmerkezlik yok.** CR3BP halosunu Dünya'nın eliptik yörüngesinde katı
   biçimde izlemek **yılda 30–32 m/s**'ye mal oluyor (ölçtük; makro `eccDvMin`–`eccDvMax`). Sebep: 665.000 km'lik
   yörünge, potansiyelin yıllık "nabzını" noktadan çok daha fazla hissediyor.
   Gerçek görevler bu yüzden referansı tam efemeris modelinde tasarlıyor. Biz bunu
   yapmadık. Halo deneyi CR3BP + SRP üzerinde. "Neden dışmerkezlik yok?" diye
   sorulursa cevap bu, ve bu bir bulgu.

## Navigasyon hatası (düzlemsel L1, k = 1)

Hata 0,1×, 0,3×, 1×, 3×, 10× ile çarpıldı. Bias-LQR (Kalman filtreli) hatanın
ne kadar olduğunu biliyor.

- **DR-PPO:** 0,1×'te zarfın ~1,00 katı, 1×'te ~1,05–1,09, 10×'ta **2,9–5,1 katı**.
  Gürültü büyüdükçe filtreli klasik açık ara önde.
- **DRN-PPO** (hata 0,1–10× rastgele, CI'da eğitildi): 10×'ta 2,4–2,7. Biraz
  yardım ediyor, açığı kapatmıyor.
- **LSTM-PPO:** 10×'ta 1,14–1,54. Bellek, gürültüyü süzmeye yardım ediyor.
- **RES-PPO** (Kalman filtresinin üstünde): her düzeyde **1,01–1,03**. Filtre
  zaten orada.
- **Sadece ham LQR'ye karşı:** DR-PPO 1×'te 0,43–0,68 katı yakıtla daha ucuz,
  3×'te 0,84–1,13 (1/5 domine), 10×'ta 1,38–2,44 (**5/5 domine**). Toparlanmada
  ham LQR her hata düzeyinde 5/5 domine ediyor. Yani ağ orta düzey gürültüyü ham
  LQR'den iyi süzüyor, büyük gürültüde değil; Kalman filtresi hep daha iyi.

## Dünya–Ay L1 ve L2 (AYAP bağlantısı)

- μ = 0,01215; L1 Ay'dan **58.019 km**, L2 **64.515 km** uzakta. Hata L1'de
  **1,48 günde**, L2'de **2,01 günde** e katına çıkıyor. Güneş–Dünya'dan 15 kat
  hızlı. Bu yüzden kontrol günde 4 kez (6 saatte bir).
- Burada **navigasyon gürültüsü her şeyi belirliyor:** ham LQR L1'de yılda
  4,0 m/s, LQG **0,44 m/s**. ~10 kat fark. Doğruluğu gevşetmek bu tabanı
  düşürmüyor.
- **Ham PPO:** yılda 2,6–2,9 m/s. Tüm klasik zarfın ~6 katı, ama **filtresiz
  klasiklerin 0,61–0,71 katı ve hiçbiri tarafından domine edilmiyor (L1, 5/5)**.
  L2'de 0,52–0,62. Toparlanmada da 0,70–0,92. Dikkat: LQG de aynı ölçümleri
  alıyor ve ham PPO'yu ~6 kat farkla domine ediyor; fark bilgide değil, filtrede.
  **Taze tohumlarda** (denetim Ö3, filtresiz ailelerin zarf yakını tasarımları
  da uçuruldu): L1 0,60–0,70, L2 0,52–0,61, yine 5/5 domine edilmiyor. Sonuç
  taze tohumlarda da tutuyor.
- **EKF'li PPO:** zarfın **1,04–1,17 katı** (L1, 5'ten 2'si domine edilmiyor) ve
  **1,07–1,32** (L2, 5'ten 3'ü). Filtreli klasiğe çok yaklaşıyor ama geçmiyor.

### Rapora nasıl yazılır (AYAP)

- "Yalnızca kütle oranı ve birimler değiştirilerek yöntem Dünya–Ay sistemine
  taşındı; bu, Ay programımızın ileride yapabileceği libration noktası
  görevlerine uygulanabilirliğine ilk adım." **Bu kadar.** Dünya–Ay modeli saf
  CR3BP: Güneş, Ay'ın dışmerkezliği ve SRP yok, yani Faz 7–9'daki gibi
  modellenmemiş bir bozucu da yok. "Sonuç taşınıyor" deme.
- "AYAP-1'in yörüngesini kontrol ettim" **deme**. AYAP-1 bir libration noktası
  görevi değil.

## Tek cümlelik özet (jüriye)

"Halo yörüngesinde, farklı navigasyon hatalarında ve Dünya–Ay sisteminde de
aynı tabloyu bulduk, ama PÖ'nün üstünlüğü dar: yalnızca filtresiz klasik
kontrolcüleri, Dünya–Ay'da ve SRP'li halo'da tutmada, varsayılan navigasyon
hatasına kadar geçiyor. SRP'siz halo'da ham LQR bile onu yeniyor; Kalman
filtreli klasik her yerde en az onun kadar iyi. PÖ'nün kazancı modelleme
emeğinden tasarruf."

## Yeniden üretim

```bash
make phase10          # klasik taramalar + gürültü + karşılaştırma (~2,5 sa, 2 çekirdek)
make paper-assets rapor-assets
```

Ajanları yeniden eğitmek: `train/phase10` branch'ine push → CI 35 işi paralel
koşturur (~35 dk), sonra `collect-artifacts` ile modeller bir branch'e alınır.
