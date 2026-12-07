# Parça Bazlı Ekspertiz Hasar Karar Matrisi (13 Parça Grubu + Fallback)

Bu kılavuz, `app/vision.py` tarafından üretilen **13 parça grubu** (`PART_GROUP_TR`) + `Bilinmeyen Parça` ve **6 hasar sınıfı** (`DAMAGE_TR`) için parça bazlı ön değerlendirme kurallarını tanımlar. Tüm 2D `%` şiddet bantları (`Küçük < %5`, `Orta %5–%20`, `Büyük > %20`) sistem içi proxy değerlerdir; kesin karar fiziki eksper ve servis ölçümüne tabidir.

---

## Tampon (`front-bumper`, `back-bumper`) — Hasar Karar Matrisi
* **Parça Niteliği:** Boyalı/ham plastik dış kaplama (PP, PP+EPDM termoplastik veya PUR termoset); arkasında enerji emici köpük, tampon demiri (travers) ve ADAS radar/park sensörleri bulunur.
* **Çizik (`scratch`):**
  * `Küçük` (`< %5`): Başka araç boya transferi ise önce **Pasta-Cila**; boya kalktıysa **Mini Yama / Lokal Boya** (Mini Onarım fiziksel sınırı: 20 cm çap; AZT `K2`).
  * `Orta` (`%5–%20`): **Lokal veya Tam Tampon Boya** (AZT `K2` / derin çizikte `K3`).
  * `Büyük` (`> %20`): **Tam Tampon Boya** (AZT `K2/K3`). Sadece çizik nedeniyle parça değişimi **önerilmez**.
* **Göçük (`dent`):**
  * `Küçük` / `Orta` (`<= %20`): Sac PDR değil, **Plastik Sıcak Şekillendirme (Isı ile Düzeltme) + Esnek Astar + Boya** (AZT `K3`).
  * `Büyük` (`> %20`): Kalıcı form bozukluğu veya bağlantı kulaklarında kopma varsa **Tampon Değişimi + Boya** (AZT `K1N/K1G/K1R`).
* **Çatlak / Yırtık (`crack`):**
  * `Küçük` / `Orta` (sensör/radar bölgesi dışı ve gövde bütünlüğü korunuyorsa): Termoplastik (PP/PP+EPDM) gövdede üretici izin veriyorsa ve kırık ağızları özgün konumunda birleşiyorsa **Plastik Kaynak + Esnek Astar + Boya** (Mini Onarım plastik tamiri kapsamına girebilir; termoset PUR parçada farklı onarım prosedürü aranır).
  * Çoklu bağlantı ayağı kopması, kalıcı form kaybı, eksik parça veya ADAS radar yayın alanında hasar varsa (şiddetten bağımsız olarak) **Tampon Değişimi + Boya** değerlendirilir. *(Not: %5/%20 2D görüntü oranları tek başına otomatik kaynak veya değişim kesim eşiği değildir.)*
* **ADAS / Radar & Gizli Hasar Notu:** Ön/arka köşe radarı bulunan araçlarda üretici kurallarına göre radar yayın alanında plastik kaynak/macun yapılamaz ve boya toplam film kalınlığı (ör. ≤ 300 µm) sınırına uyulur; ultrasonik sensörler boya öncesi sökülür. Sökümde enerji emici köpük, tampon demiri, yan kızak, far alt ayağı, radar braketi, aktif panjur ve arka panel kontrol edilir.

---

## Kapı (`left_front-door`, `left_back-door`, `right_front-door`, `right_back-door`) — Hasar Karar Matrisi
* **Parça Niteliği:** Cıvatalı sac veya alüminyum dış kaporta paneli; içinde çelik yan darbe kirişi, cam kriko/rayı ve kilit mekanizması bulunur.
* **Çizik (`scratch`):**
  * `Küçük` (`< %5`): **Pasta-Cila / Rötuş / Lokal Boya** (Mini Onarım: 30 cm'ye kadar; AZT Zone B/C).
  * `Orta` / `Büyük` (`>= %5`): **Tam Kapı Boya** (AZT Kademe II/III). Değişim önerilmez.
* **Göçük (`dent`):**
  * `Küçük` (`< %5`): Boya hasarsız ve erişilebilirse **Boyasız Göçük Düzeltme (PDR)** (Mini Onarım: 5 cm); boya hasarlıysa **Göçük Düzeltme (DR, 10 cm) + Lokal Boya (PR)**.
  * `Orta` (`%5–%20`): **Kaporta Düzeltme + Tam Kapı Boya** (DeKoLaKa Kademe II–III, AZT Kademe III).
  * `Büyük` (`> %20` veya kordon/kenar flanş/darbe kirişi hasarı): Sac uzaması, iç yan darbe kirişi bükülmesi, alüminyum kapı çatlağı veya ekonomik onarım eşiği nedeniyle **Kapı Değişimi + Boya** fiziki eksperce değerlendirilir.
* **Çatlak / Yırtık (`crack`):** Metal sacda yırtılma veya delinme varsa mukavemet kaybı nedeniyle dış sac (door skin) ayrı servis parçası olarak üretici prosedüründe sunuluyorsa **Dış Sac Değişimi**, aksi halde **Kapı Komple Değişimi + Boya** değerlendirilir.
* **Gizli Hasar Notu:** Kapı kilit mekanizması, cam krikosu/motoru, ayna soketi, kapı içi yan darbe sensörü, menteşeler ve A/B direği menteşe bağlantı noktaları kontrol edilir.

---

## Çamurluk (`left_fender`, `right_fender`, `left_quarter-panel`, `right_quarter-panel`) — Hasar Karar Matrisi
* **Parça Niteliği (Kritik Ayrım):**
  * **Ön Çamurluk (`left_fender`, `right_fender`):** Cıvatalı sökülebilir paneldir; yeni parça maliyeti görece düşük olduğundan orta-büyük deformasyonda ekonomik eşik hızlı aşılır ve değişim kolay tercih edilir.
  * **Arka Çamurluk (`left_quarter-panel`, `right_quarter-panel`):** Gövdeye ve C direğine **kaynaklı sabit paneldir**. Kesme-kaynak yüksek işçilik ve 2. elde ciddi değer kaybı yarattığından eksperler **onarımı azami ölçüde önceliklendirir**; sadece yırtık, aşırı katlanma veya iç davlumbaz çökmesinde kesme-kaynak değişim onaylanır.
* **Çizik (`scratch`):**
  * `Küçük` (`< %5`): **Pasta-Cila / Lokal Boya** (Mini Onarım: 30 cm).
  * `Orta` / `Büyük` (`>= %5`): **Tam Çamurluk Boya** (Arka çamurlukta C direği geçişi gerekebilir).
* **Göçük (`dent`):**
  * `Küçük` (`< %5`): Boya sağlamsa **PDR** (5 cm); boya hasarlıysa **DR + Lokal Boya** (10 cm).
  * `Orta` (`%5–%20`):
    * **Ön Çamurluk (`fender` — cıvatalı):** `%5–%15` arası yumuşak göçükte **Kaporta Düzeltme + Boya**; ancak tekerlek kemerinde keskin katlanma varsa, **`Göçük >= %15`** ise veya çizikle birleşip `genel_siddet: Büyük` (`> %20`) oluyorsa kalın macunla onarım (AZT azami 3 aşamalı ince dolgu standardına aykırıdır) yerine **Ön Çamurluk Değişimi + Boya** birincil öneri olarak verilir.
    * **Arka Çamurluk (`quarter-panel` — kaynaklı):** Kesme-kaynak yüksek işçilik ve değer kaybı yarattığından **Kaporta Düzeltme + Boya** önceliklidir.
  * `Büyük` (`> %20` veya `genel_siddet: Büyük`): **Ön çamurlukta (`fender`) birincil öneri Ön Çamurluk Değişimi + Boya**dır (fiziki kontrol teyidiyle). Arka çamurlukta (`quarter-panel`) sac uzaması/iç çökme durumuna göre **Kapsamlı Düzeltme veya Kesme-Kaynak Değişim** değerlendirilir.
* **Çatlak / Yırtık (`crack`):** Sac yırtılmasında **Parça Değişimi + Boya** (arka çamurlukta üretici kesim noktalarından kaynaklı değişim, AZT `I-E`).
* **Gizli Hasar Notu:** Ön çamurlukta podye/amortisör kulesi, far tırnakları, tampon braketi, silecek suyu deposu ve rot/salıncak; arka çamurlukta iç davlumbaz, bagaj havuzu yan duvarı, yakıt depo yuvası, arka stop yuvası ve kör nokta radarı (BSM) kontrol edilir.

---

## Kaput (`hood`) — Hasar Karar Matrisi
* **Parça Niteliği:** Cıvatalı yatay sac veya alüminyum panel; önden darbede katlanma (burkulma) ve yaya koruma güvenliği taşır. **AZT Zone A (yatay yüzey)** olduğundan spot/lokal boya teknik olarak uygun değildir.
* **Çizik (`scratch`):**
  * `Küçük` (`< %5`): Vernik düzeyindeyse **Pasta-Cila / Rötuş**; boya kalktıysa Zone A kuralı gereği çoğunlukla **Tam Kaput Boya**.
  * `Orta` / `Büyük` (`>= %5`): **Tam Kaput Boya** (AZT Kademe II/III, çizilmez vernik +0,3 saat).
* **Göçük (`dent`):**
  * `Küçük` (`< %5`): İç takviye kafesi dışında ve boya sağlamsa **PDR** (5 cm; dolu hasarında alüminyum dahil PDR).
  * `Orta` (`%5–%20`): Sac kaputta **Kaporta Düzeltme + Tam Kaput Boya**; **alüminyum kaputta** keskin katlanma veya kenar hasarı varsa değişim olasılığı yüksektir.
  * `Büyük` (`> %20` veya ön burun/iç iskelet katlanması): Yaya güvenliği ve burkulma bölgesi bütünlüğü nedeniyle **Kaput Değişimi + İç/Dış Boya**.
* **Çatlak / Yırtık (`crack`):** **Kaput Değişimi + Boya**.
* **Gizli Hasar Notu:** Menteşeler, amortisörler, kaput kilidi, ön panel (radyatör taşıyıcı), radyatör/klima kondanseri, far üst kulakları ve aktif yaya koruma (pop-up hood) sensörleri kontrol edilir.

---

## Bagaj (`trunk`) — Hasar Karar Matrisi
* **Parça Niteliği:** Cıvatalı arka kapak (sedan sac/alüminyum; hatchback/SUV arka camlı tailgate veya kompozit/termoplastik). Sedan üst yatay yüzey **AZT Zone A** (spot boyaya uygun değil), dikey yüzey **Zone B/C**'dir.
* **Çizik (`scratch`):** `Küçük` (`< %5`): **Pasta-Cila / Rötuş** (dikey yüzeyde kenara yakın uygunsa **Lokal Boya**; üst yatay yüzeyde tam boya); `Orta`/`Büyük`: **Tam Bagaj Kapağı Boya**.
* **Göçük (`dent`):**
  * `Küçük` (`< %5`): Sac/alüminyum kapakta **PDR** (5 cm) veya dikey yüzeyde **DR + Lokal Boya** (üst yatay yüzeyde tam boya gerekir; kompozit/termoplastik bagaj kapağında metal PDR uygulanmaz, plastik/kompozit onarım prosedürü izlenir).
  * `Orta` (`%5–%20`): **Kaporta Düzeltme + Boya** (kompozit kapakta malzeme/üretici onarım iznine bakılır).
  * `Büyük` (`> %20` veya kilit/alt flanş/cam çerçevesi bükülmesi): Kapanma geometrisi ve arka cam oturma sızdırmazlığı nedeniyle **Bagaj Kapağı Değişimi + Boya** (kompozit kapakta kırık/çatlakta doğrudan değişim).
* **Çatlak / Yırtık (`crack`):** **Bagaj Kapağı Değişimi + Boya**.
* **Gizli Hasar Notu:** Arka panel (travers), bagaj havuzu (stepne yuvası), elektrikli bagaj motor/amortisörleri, kilit karşılığı, geri görüş kamerası, bagaj içi stoplar ve fitil sızdırmazlığı kontrol edilir.

---

## Tavan (`roof`) — Hasar Karar Matrisi
* **Parça Niteliği:** Kaynaklı yapısal üst gövde paneli (A/B/C direkler ve tavan traversleriyle bütünleşik). **AZT Zone A** olduğundan spot boyaya uygun değildir. Türkiye 2. el piyasasında en yüksek değer kaybını yaratan paneldir.
* **Çizik (`scratch`):**
  * `Küçük` (`< %5`): Vernik düzeyindeyse **Pasta-Cila / Rötuş** (boya kaydı oluşturmamak için öncelikli); boya katmanı aşıldıysa Zone A gereği **Komple Tavan Boya** (değer kaybı uyarısı ile).
  * `Orta` / `Büyük` (`>= %5`): **Komple Tavan Boya** (parça değişimi önerilmez, değer kaybı notu düşülür).
* **Göçük (`dent`):**
  * `Küçük` (`< %5`) ve Dolu Hasarı: **Boyasız Göçük Düzeltme (PDR)** mutlak önceliktir (değer kaybını önler; Ray Sigorta dolu teminatında adet sınırsız PDR uygulanabilir).
  * `Orta` (`%5–%20`): İç travers/direk sağlamsa **Kaporta Düzeltme + Komple Tavan Boya**.
  * `Büyük` (`> %20` veya direk/travers bükülmesi): Tavan sacında aşırı uzama, sunroof/cam çerçevesi deformasyonu varsa **Tavan Sacı Değişimi**; SEDDK 2025/12 Genelgesi Ek-1 gereği tavan sacı veya direk/taşıyıcı travers hasarlarında onarım bedeli %60'ın altında kalsa dahi eksper değerlendirmesiyle **Ağır Hasar / Pert Değerlendirmesi** yapılabilir.
* **Çatlak / Yırtık (`crack`):** **Tavan Sacı Değişimi** (panoramik cam tavanda cam/kaset değişimi).
* **Gizli Hasar Notu:** Tavan iç traversleri, A/B/C direk üst birleşimleri, yan perde hava yastıkları (curtain airbag), sunroof kızak/tahliye hortumları, ön/arka cam gerilmesi ve anten/GPS modülü kontrol edilir.

---

## Marşpiyel (`left_rocker-panel`, `right_rocker-panel`) — Hasar Karar Matrisi
* **Parça Niteliği:** Çok katmanlı, arkası kapalı kutu profil **taşıyıcı yan eşik** veya bazı modellerde bunun üzerine takılan **sökülebilir plastik dış kaplama (rocker cover)**. **AZT Zone C** (alt yüzey) olsa da spot boya yalnızca genel AZT spot şartları sağlandığında uygulanır; arkası kapalı çelik eşikte klasik **masaj PDR UYGULANAMAZ** (Anadolu/Ray Sigorta resmî istisnası).
* **Çizik (`scratch`):** `Küçük` / `Orta`: **Lokal Boya (AZT şartlarıyla) veya Parça Boya + Pütür** (Mini Onarım PR: 30 cm); `Büyük`: **Tam Marşpiyel Boya + Pütür**.
* **Göçük (`dent`):**
  * Önce hasarın **sökülebilir plastik dış kaplamada** mı yoksa **altındaki sac taşıyıcı eşikte** mi olduğu ayırt edilir (yalnız plastik kapak hasarlıysa kapak onarımı/değişimi yeterlidir).
  * `Küçük` / `Orta` (`<= %20`, sadece dış sacda): **Puntalı Çektirme (Spotter / DR) + Pütür + Lokal/Tam Boya** (DeKoLaKa Zorluk III).
  * `Büyük` (`> %20`, kriko noktası çökmesi veya iç takviye bükülmesi): **Kesme-Kaynak Marşpiyel Değişimi + İç Kavite Mumlama + Boya**.
* **Çatlak / Yırtık (`crack`):** Taşıyıcı eşikte yırtılma nedeniyle **Marşpiyel Değişimi** (SEDDK 2025/12 Ek-1 gereği taban sacı ile birlikte marşpiyel hasarında eksper kararıyla **Ağır Hasar** değerlendirmesi gündeme gelebilir).
* **Elektrikli Araç (EV) & Gizli Hasar Notu:** EV araçlarda marşpiyel batarya paketini koruyan birincil yan çarpışma bariyeridir; üretici limitini aşan ezikte batarya güvenliği kontrolü ve değişim zorunlu olabilir. Söküm/kontrolde iç takviye profili, kriko yuvası, B direği alt ayağı, yakıt/fren/HV kabloları ve iç paslanma koruması incelenir.

---

## Ön Panjur (`grille`) — Hasar Karar Matrisi
* **Parça Niteliği:** Plastik/krom ön ızgara veya motorlu aktif panjur (active shutter); üzerinde ADAS radar amblemi/ön kamera bulunabilir.
* **Çizik (`scratch`):** Boyalı dekoratif çerçevede lokal/tam boya (AZT K2); krom kaplama veya ham dokulu plastikte giderilemeyen derin çizikte **Çıta veya Panjur Değişimi**.
* **Göçük (`dent`) / Çatlak / Yırtık (`crack`):** Tek klips/çıta kırıksa alt parça değişimi; ana çerçeve çatlağı, çoklu lamel kopması veya aktif panjur kanat/motor hasarında **Ön Panjur Değişimi** (plastik kaynak genelde önerilmez).
* **Radar Amblemi & Gizli Hasar Notu:** Ön radar arkasındaki/önündeki amblem ve çevresi üretici kuralları gereği boyanamaz veya modifiye edilemez; hasarlı radar amblemi orijinal parça koduyla değiştirilir. Sökümde radar/kamera ayakları, hava kanalları, kaput kilit taşıyıcısı, radyatör üst bağlantıları ve aktif panjur motor soketi kontrol edilir.

---

## Far / Stop (`left_headlight`, `right_headlight`, `left_tail-light`, `right_tail-light`) — Hasar Karar Matrisi
* **Parça Niteliği:** Optik aydınlatma grubu (halojen, Xenon, LED / Matrix LED). Optik lenslere AZT plastik boya uygulanmaz.
* **Far / Lamba Kırığı (`lamp broken`) & Çatlak / Yırtık (`crack`):**
  * Dış lens kırık/çatlaksa, su alma riski varsa veya entegre LED dizisi/iç reflektör hasarlıysa **Far / Stop Komple Değişimi** (ayrı servis edilen orijinal dış lens/sürücü modülü varsa o alt parça değerlendirilir).
  * Dış cam sağlamsa ve yalnızca montaj tırnağı kırıldıysa üretici onaylı **Tırnak Tamir Kiti** ile onarım + far ayar kontrolü (Thatcham kriterleri; gövde yırtıldıysa değişim).
* **Çizik (`scratch`):** Yüzeysel dış lens çiziklerinde yalnızca **üretici talimatı izin veriyorsa** ve optik/UV kaplama bozulmuyorsa **Far/Stop Polisaj** değerlendirilir (Thatcham §4.3.5); optik netlik veya UV katmanı zarar gördüyse değişim değerlendirilir.
* **Göçük (`dent`):** Gövde/yuva ezilmesinde **Far / Stop Değişimi** + far/stop yuva sacı kontrolü.
* **Gizli Hasar Notu:** Alt montaj ayakları, far ayar motoru, arka kapak/conta, sokette su/oksit izi, Matrix/Adaptif farda temel ayar & kodlama, arkada stop yuvası sacı ve bagaja su girişi kontrol edilir.

---

## Cam (`windshield`, `back-windshield`, `left_front-window`, `left_back-window`, `right_front-window`, `right_back-window`) — Hasar Karar Matrisi
* **Parça Niteliği:** Lamine ön cam veya temperli (bazen lamine) yan/arka camlar.
* **Cam Kırığı (`glass shatter`):** Ön, arka veya yan camda parçalanma/kırık durumunda güvenlik gereği kesin **Cam Değişimi** (poliçe özel şartına bağlı olarak yıllık 1 adet cam değişiminde hasarsızlık indiriminin korunup korunmadığı poliçeden kontrol edilir).
* **Çatlak / Yırtık (`crack`):**
  * **Ön Cam:** Yalnızca dış katmanda, 1 TL madeni paradan küçük, kenardan ≥ 6 cm uzakta, sürücü görüş alanı ve ADAS kamera alanı dışındaki lokal taş izleri **Reçine Tamiri** (Carglass teknik kabul kriteri; bazı poliçeler 10 cm'ye kadar çatlağı mini onarım tanımına alsa da görüş/kamera alanındaysa teknik olarak değişim gerekir). Kenara yürüyen veya görüş/kamera alanındaki çatlaklarda **Ön Cam Değişimi**.
  * **Yan / Arka Cam:** Temperli camda onarım yapılmaz, **Cam Değişimi**.
* **Çizik (`scratch`):** Hafif silecek/yüzey çiziklerinde cam polisaj değerlendirilir; görüşü bozan derin çizikte **Cam Değişimi**.
* **Gizli Hasar Notu:** Cam yapışma flanşında eğrilik/pas, ADAS ön kamera braketi ve değişim sonrası **ADAS kamera kalibrasyonu**, yağmur/ışık sensörü pedi, yan camda kapı içi kırık cam temizliği, kızak/kriko ve su bariyeri, arka camda rezistans/anten uçları kontrol edilir.

---

## Ayna (`left_mirror`, `right_mirror`) — Hasar Karar Matrisi
* **Parça Niteliği:** Boyalı kapak, ayna camı (ısıtmalı/karartmalı/kör nokta ikazlı), sinyal, katlama/ayar motoru ve çevre görüş (360°) kamerası barındıran dış grup.
* **Çizik (`scratch`):** Yalnızca boyalı kapakta ise **Ayna Kapağı Boya** (AZT `K2`) veya **Kapak Değişimi** (tampon 20 cm mini onarım hakkı ayna kapağına taşınmaz).
* **Göçük (`dent`) / Çatlak / Yırtık (`crack`):** Sadece ayna camı kırıksa ve gövde sağlamsa **Ayna Camı Değişimi**; gövde/taban/menteşe kırığı, katlama mekanizması veya boşluk/titreme varsa **Komple Yan Ayna Değişimi** (+ boyalı kapak aktarımı/boyası).
* **Gizli Hasar Notu:** Kapı sacı ayna bağlantı bölgesi eğilmesi, kapı içi kablo soketi ve 360° çevre görüş kamerası bulunan araçlarda ayna sök-tak sonrası **kamera kalibrasyonu** kontrol edilir.

---

## Tekerlek (`left_front-wheel`, `left_back-wheel`, `right_front-wheel`, `right_back-wheel`) — Hasar Karar Matrisi
* **Parça Niteliği:** Lastik (kauçuk/kord) + Jant (alüminyum alaşım veya çelik) + TPMS basınç sensörü.
* **Patlak Lastik (`tire flat`):**
  * **Sırt Bölgesi Delinmesi:** Önce sızıntı kaynağı (sırt deliği, supap, jant dudağı) tespit edilir. En fazla **6 mm çaplı** sırt deliği, lastik janttan sökülüp iç yüzey incelendikten sonra iç karkas sağlamsa ve lastik **run-flat** üretici kısıtına takılmıyorsa **İçten Mantar Yama (Lastik Tamiri)** (dıştan fitil kalıcı onarım sayılmaz; run-flat lastiklerde pek çok üretici tamire izin vermez veya tek sefer/hız kısıtı uygular).
  * **Yanak / Omuz Yırtığı, Balon, Basınçsız Sürüş Ezilmesi:** Tamir edilemez; **Lastik Değişimi** (+ rot-balans; aks diş derinliği farkına göre çift lastik değerlendirmesi).
  * **Kasko Teminat Uyarısı (TSB A.4.15):** Çarpma/kaza ile nedensellik bağı varsa kaza dosyasına girer; tek başına münferit lastik hasarında ek teminat, muafiyet ve eskime/diş derinliği kesintisi kontrol edilir.
* **Çizik (`scratch`) / Göçük (`dent`) / Çatlak (`crack`) — Jant Hasarı:**
  * Yalnızca yüzeysel boya/vernik sürtmesiyse, jant daha önce yeniden işlenmemiş/torna edilmemişse ve radyal/yanal salgı tolerans içindeyse **Jant Kozmetik Yenileme / Boya** (EUWA §§5–6 kriterleri).
  * Jant kolunda/göbeğinde çatlak, bijon yuvası deformasyonu veya yapısal eğrilik varsa **hem çelik hem alüminyum jantlarda** EUWA yapısal ret kriterleri gereği kaynak veya presle doğrultma onaylanmaz; **Jant Değişimi** önerilir.
* **Gizli Hasar Notu:** İç lastik yanağı, TPMS sensörü, porya/rulman, rot başı, salıncak, amortisör ve ön/arka düzen (rot-balans) geometrisi kontrol edilir.

---

## Plaka (`license-plate`) — Hasar Karar Matrisi
* **Parça Niteliği:** Resmî tescil plakası ve plastik plakalık. Kaporta/boya veya AZT kapsamına girmez.
* **Çizik (`scratch`) / Göçük (`dent`) / Çatlak (`crack`):**
  * Yalnızca plastik plakalık kırıksa ve plaka levhası okunaklıysa **Plakalık Değişimi**.
  * Resmî plaka levhası kırık, katlanmış veya reflektif/kabartma okunurluğu bozulmuşsa elde boyama yapılamaz; **Araç Tescil Yönetmeliği Madde 40** kapsamında noter ve yetkili basım noktasından **Resmî Plaka Yeniden Basımı**.
* **Gizli Hasar Notu:** Plakalık arkasındaki tampon çatlağı, bağlantı yuvaları, arkada bagaj sacı, plaka aydınlatması ve geri görüş kamerası taşıyıcısı kontrol edilir.

---

## Bilinmeyen Parça (`null` — Kadraj/Açı Kısıtı Fallback) — Hasar Karar Matrisi
* **Ne Zaman Tetiklenir:** Hasarlı bölge fotoğrafta kısmi/ters açıda kaldığı için parça segmentasyon modeli parçayı netleştiremediğinde. *(Not: Bu durumda çıkan oran parça yüzeyi değil tüm görsel alanına oranı `gorsel_hasar_orani_pct` olduğundan parça şiddeti belirsiz kabul edilir.)*
* **Karar Akışı:**
  * **6 hasar sınıfı için genel ön değerlendirme:** `Çizik` $\rightarrow$ lokal/tam parça boya değerlendirmesi; `Göçük` $\rightarrow$ şiddetine göre PDR veya kaporta düzeltme + boya; `Çatlak / Yırtık` $\rightarrow$ plastikse plastik kaynak/değişim, sac ise değişim değerlendirmesi; `Cam Kırığı` $\rightarrow$ cam değişimi (yan ayna camı / panoramik cam dahil kontrol); `Far / Lamba Kırığı` $\rightarrow$ far/stop/ayna sinyali ünitesi kontrolü ve değişim değerlendirmesi; `Patlak Lastik` $\rightarrow$ sızıntı kaynağı ve yanak/sırt kontrolü ile tamir/değişim + TSB A.4.15 teminat kontrolü.
  * Raporda mutlaka **"Hasarlı parça kadraj açısından tam doğrulanamadığı için parça şiddeti belirsizdir; geniş açılı fotoğraf ve fiziki eksper kontrolü zorunludur"** uyarısı yer alır.
