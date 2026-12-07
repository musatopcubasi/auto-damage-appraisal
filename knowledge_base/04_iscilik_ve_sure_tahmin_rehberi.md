# İşçilik Saati ve Servis Teslim Süresi Tahmin Rehberi

> **Doğrulanmış Standart Referanslar (`knowledge_base/official_pdfs/`):**
> * `05_azt_paint_calculation_v2020.pdf` — AZT Paint Calculation System Description v.2020 (REFA saat birimleri, hazırlık/karıştırma/renk süreleri)
> * `06_dekolaka_ausbeularbeiten_2020.pdf` — DeKoLaKa (2020) Kaporta Göçük Düzeltme Formülü (`10 AW = 1 saat`)
> * Audatex/DAT sistemlerinde birim dönüşümü (ör. `10 WU = 1 saat`, `10 AW = 1 saat` veya `12 AW = 1 saat`) markaya/ülke ve çıktı başlığındaki yapılandırılmış zaman tabanına göre değişir; dönüştürme öncesi ekspertiz çıktısındaki zaman birimi tabanı kontrol edilir.

> **Önemli Not:** Aşağıdaki tablolarda **fiili işçilik saati** (usta/kabin aktif çalışma saati) ile **tahmini teslim süresi** (boya/astar/yapıştırıcı kuruma, güvenli sürüş bekleme ve servis planlama dahil iş günü) ayrı verilmiştir; idari ekspertiz/randevu ve parça tedarik beklemeleri ayrıca eklenir. Kesin süre marka/modelin Audatex/DAT kataloğuna göre değişir.

---

## İdari ve Ekspertiz Bekleme Süreleri
* **Sigorta Ekspertiz & Eksik Belge Süreci:** İhbar sonrası eksper ataması, randevu ve söküm izni dosyanın niteliğine göre yürütülür (TSB Kasko B.3 §3.1 gereği sigortacının eksik belge bildirim süresi 3 iş günüdür; tamir onayı için sabit genel bir süre yoktur).
* **Mini Onarım Dosyaları:** Anlaşmalı mini onarım merkezlerinde (Auto King / RS Servis) eksper ataması gerekmediğinden randevu ile hızlı işleme alınır.
* **DeKoLaKa Kaporta Düzeltme Formülü (`06_dekolaka_ausbeularbeiten_2020.pdf`, s. 2):**
  * 1. parça: `Toplam AW = (Alan [dm²] × Zorluk Katsayısı) + 7 AW`
  * Her ek parça: `Toplam AW = (O parçanın ölçülen Alanı [dm²] × O parçanın Zorluk Katsayısı) + 2 AW` (`10 AW = 1 saat`; başlanan her 1 dm² ızgara karesi tam dm² olarak sayılır).
  * Zorluk Katsayıları: **I = 1,0** (sığ/erişilebilir), **II = 1,5** (orta), **III = 2,5** (keskin katlanma, kordon, sac uzaması, kapalı marşpiyel).
* **AZT Boya Hazırlık Süresi (`05_azt_paint_calculation_v2020.pdf`, s. 10):** 2 katlı su bazlı boyada örnek tam parça siparişinde (ör. sökülmemiş ön boyasız 1,7 sa / ön boyalı 2,1 sa veya sökülü parça 0,5 sa hazırlık + 0,3 sa karıştırma + 0,3 sa renk kartı) hazırlık toplamı boya aşamasına ve söküm durumuna göre değişir (**araç üstü örneklerde 2,3 – 2,7 saat**); spot boya tek nokta toplamı **2,0 saat**tir. Çizilmez vernikte yatay panele **+0,3 saat**, dikey panele **+0,1 saat** eklenir.

---

## Kaporta ve Boya İşlemleri Süre Tablosu (Tek Parça)

| Parça & İşlem Türü | Fiili İşçilik (Saat) | Tahmini Teslim (İş Günü) | Teknik Açıklama |
| :--- | :---: | :---: | :--- |
| **Pasta-Cila / Yüzeysel Rötuş** | 1 – 2 saat | **Aynı gün (0,5 gün)** | Fırın boya gerektirmez. |
| **Boyasız Göçük Düzeltme (PDR — Kapı/Çamurluk/Kaput/Bagaj)** | 2 – 4 saat | **Aynı gün – 1 iş günü** | Boya ve kuruma beklemesi yoktur. |
| **Tavan PDR (Tekil / Çoklu Dolu)** | 3 – 5 saat *(dolu: 1–3 gün)* | **1 – 3 iş günü** | Tavan döşemesi söküm-takımı dahildir. |
| **Lokal (Spot) Boya (Zone B/C)** | 2 – 5 saat | **1 – 2 iş günü** | AZT spot boya (~2 sa) + kuruma/vernik beklemesi. |
| **Tam Parça Boya (Kapı / Ön Çamurluk / Kaput / Bagaj)** | 4 – 8 saat | **1 – 2 iş günü** | Söküm-takım, astar, fırın boya ve pasta-cila. |
| **Plastik Tampon Onarımı (Sıyrık / Kaynak) + Boya** | 3 – 8 saat | **1 – 2 iş günü** | Söküm, plastik kaynak/şekillendirme, esnek astar (AZT K2/K3) ve boya. |
| **Tampon Değişimi + Boya** | 5 – 9 saat | **2 – 3 iş günü** *(stoktaysa)* | Mekanik sök-tak (~0,5–1 sa) + yeni parça boyası (AZT K1N/K1G/K1R) + sensör aktarımı. |
| **Kaporta Düzeltme + Boya (Kapı / Ön Çamurluk / Kaput / Bagaj)** | 8 – 14 saat | **2 – 4 iş günü** | DeKoLaKa düzeltme + macun/astar + kuruma + AZT Kademe III boya. |
| **Cıvatalı Panel Değişimi + Boya (Kapı / Ön Çamurluk / Kaput / Bagaj)** | 6 – 14 saat | **2 – 5 iş günü** *(stoktaysa)* | Yeni parça iç/dış boya (AZT I-M) + mekanizma/cam aktarımı + aralık ayarı *(iç yüzey boya + mekanizma aktarımı üst sınıra çıkarır)*. |
| **Arka Çamurluk (Quarter Panel) Düzeltme + Boya** | 10 – 16 saat | **3 – 5 iş günü** | Kaynaklı panelde dikkatli doğrultma + C direği geçiş boyası. |
| **Arka Çamurluk Kesme-Kaynak Değişim + Boya** | 16 – 26+ saat | **5 – 8 iş günü** *(stoktaysa)* | Üretici kesim noktalarından kesme, punta/kaynak, AZT I-E boya *(şasi/iç davlumbaz/idari onay eklenirse 10+ güne uzar)*. |
| **Tavan Düzeltme + Komple Boya** | 10 – 16 saat | **3 – 5 iş günü** | Tavan döşemesi/trim sökümü + geniş yatay alan boyası. |
| **Tavan Sacı Değişimi + Komple Boya** | 20 – 35+ saat | **7 – 12 iş günü** | Ön/arka cam sök-tak, yapısal yapıştırıcı/punta kaynak ve komple boya. |
| **Marşpiyel Düzeltme + Pütür + Boya** | 6 – 12 saat | **2 – 3 iş günü** | Puntalı çektirme (Zorluk III) + taş vuruk pütürü + boya. |
| **Marşpiyel Kesme-Kaynak Değişim + Boya** | 14 – 24 saat | **4 – 7 iş günü** | Kesme-kaynak + iç kavite mumlama + pütür + boya. |

---

## Trim, Optik, Cam ve Yürüyen Aksam Süre Tablosu

| Parça & İşlem Türü | Fiili İşçilik (Saat) | Tahmini Teslim (İş Günü) | Teknik Açıklama |
| :--- | :---: | :---: | :--- |
| **Ön Panjur Değişimi (Sabit / Aktif Panjur)** | 0,5 – 1,5 saat | **Aynı gün – 1 iş günü** | Boyasız stoklu parçada aynı gün; aktif panjur/radar ayarı eklenir. |
| **Far / Stop Lambası Değişimi** | 0,5 – 2 saat | **Aynı gün – 1 iş günü** | Tampon aralama, montaj ve far yükseklik/hizalama ayarı (+ Matrix kodlama). |
| **Ön Cam Taş İzi Tamiri (Reçine)** | ~0,5 saat | **Aynı gün** | Sürücü görüş ve ADAS alanı dışındaki küçük taş izleri. |
| **Ön / Arka Cam Değişimi** | 1,5 – 2,5 saat | **Aynı gün – 1 iş günü** | Yapıştırıcı güvenli sürüş bekleme süresi + gerekiyorsa ADAS kamera kalibrasyonu. |
| **Yan Cam Değişimi** | 0,75 – 2 saat | **Aynı gün** | Kapı içi kırık temizliği, kızak kontrolü ve cam montajı. |
| **Yan Ayna Değişimi (Mekanik / Kapak Boyalı)** | 0,5 – 2 saat | **Aynı gün** *(boyalıysa 1–2 gün)* | 360° kameralı aynada kamera kalibrasyonu eklenir. |
| **Jant Kozmetik Onarım / Lokal Boya (Tek Jant)** | 1 – 2 saat | **Aynı gün – 1 iş günü** | Salgı kontrolü + yüzey yenileme + balans. |
| **Lastik İçten Mantar Yama + Balans** | 0,5 – 0,75 saat | **Aynı gün** | Janttan söküm, iç yüzey kontrolü, mantar yama ve balans. |
| **Lastik Değişimi + Rot-Balans** | 0,3 – 1 saat | **Aynı gün** | Stoklu lastik değişimi (~15–20 dk) + ön düzen kontrolü. |
| **Plakalık Değişimi / Resmî Plaka Yeniden Basım** | ~0,15 saat *(montaj)* | **Aynı gün – 1 iş günü** | Resmî plaka teslimi noter ve basım noktası sürecine bağlıdır. |

---

## Çoklu Parça Paralel İşçilik Kuralı ve Süreyi Uzatan Risk Faktörleri
Birden fazla parça hasarlı olduğunda süreler birebir toplanmaz; AZT örtüşme (overlap) kuralı gereği ortak hazırlık, renk karıştırma ve kabin fırınlama süreleri tek kez sayılır ve kaporta/boya aşamaları kısmen paralel yürür *(aşağıdaki toplam iş günü aralıklarına eksper onay ve rutin servis planlama süreleri dahildir)*:
* **Küçük Hasar (1 parça lokal boya / PDR / cam / far / lastik):** **1 – 3 iş günü**
* **Orta Hasar (2–3 parça boya/düzeltme veya 1 cıvatalı parça değişimi + boya, stoklu):** **4 – 7 iş günü** *(parça stokta ve tek işlemse 2–5 günde de teslim edilebilir)*
* **Ağır Hasar (3+ parça değişimi, şasi/iç davlumbazlı arka çamurluk/marşpiyel/tavan kesme-kaynak veya mekanik hasar):** **10 – 20+ iş günü (2 – 4 hafta)** *(ek ekspertiz, tedarik ve kalibrasyon dahil)*

### Raporda Belirtilmesi Gereken Süre Risk Faktörleri
1. **Yedek Parça Tedariki:** Değişecek parça servis/distribütör stokunda yoksa sipariş süresi **+3 ila 15 iş günü** ekleyebilir.
2. **Gizli Hasar & Ek Ekspertiz:** Söküm sonrası şasi/podye, braket, darbe emici veya tesisat hasarı çıkarsa ek ekspertiz onayı (**+1 – 3 iş günü**) gerekir.
3. **ADAS / Kamera / Radar Kalibrasyonu:** Ön cam, ön/arka tampon, panjur veya 360° yan ayna söküm-takımı sonrası kalibrasyon **+0,5 – 1 iş günü** ekleyebilir.
4. **Özel Boya Tonları:** Sedefli, 3 katmanlı veya özel metalik boyalarda ton tutturma ve komşu panel geçişi (fade-out) **+0,5 – 1 iş günü** ekleyebilir.
