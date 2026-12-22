# Product design — Kullanım deneyimi ve kapsam

## 1. Ürün gereksinimleri
- PDF yükle; yalnızca ilk anlatı kesitini seçerek yaklaşık 10 saniyelik pilot başlat. Kullanıcı dilerse aynı sahnenin birden fazla çıktısını karşılaştırır.
- Çizgi romanı özetleme / recap yapma: orijinal diyalog, sahne sırası, karakter ve anlatı korunur. Aradaki hareket tamamlanabilir, yeni olay/konuşma eklenmez.
- Uzun dikey webtoon sayfası, ardışık sayfalar ve düzensiz paneller desteklenir; okuma sırası top-to-bottom; farklı dil/yön ayarı.
- Off-screen konuşmacı, iç monolog, anlatıcı, konuşma ve SFX ayrılır. Diyalogların tempo ve duygusu korunur.
- Her panel için 'preserve', 'extend', 'parallax', 'dialogue/lip-sync', 'full animation' veya 'cut' yolu gerekçeli seçilir. Kullanıcı planı değiştirebilir; zorunlu kaynak kareleri atlanmaz.
- Tercihen orijinal görseller doğrudan kullanılır veya yalnızca eksik alanları tamamlanır; yüz ve desen korunur. Özellikle aksiyon, anlamlı duygu dönüşü, el hareketleri, yürüme ve kritik diyaloğa tam animasyon ayrılır.
- Kaynak paneldeki önemli kareler 16:9 kompozisyona referans olarak taşınır; karakterler ve konumlar korunur. Farklı kompozisyonlar arasında morflama yerine kesme.
- Bölüm, kısa 4–10 saniyelik planlara bölünür; gerektiğinde 15 saniyeye uzatılabilir. Diyalog kesilmez.
- Ses kanalları ayrı düzenlenebilir; altyazılar isteğe bağlı. Türkçe/İngilizce ve kaynak dil seçenekleri; her dilin TTS kalitesi ayrıca test edilir.
- 1080p müşteri çıktısı, 24 FPS, stereo. Orijinal panelde farklı aspect ratio varsa kırpmadan genişletme veya estetik letterbox/camera reframing tercih edilir.
- CLI bileşenleri yeniden kullanılabilsin; tarayıcı arayüzünden yerel işlem yönetimi ve izleme sağlanmalı.

## 2. UX tasarımı
Koyu arka planlı sinema/kurgu stüdyosu. Fazla kart, büyük boşluk ve dekorasyon yerine kullanıcıyı aşamalar arasında yönlendiren çalışma alanı.
- Sol: proje/episode, PDF sayfa önizleme, sıralı panel şeridi, hata/eksik etiketi.
- Orta: kaynak / maskeli-temiz / 16:9 referans / video karşılaştırma; zoom/pan, oynatma ve kare bazında gezinme.
- Sağ: scene inspector. Karakterler, kaynak metin, konuşmacı, duygu, mekân, görsel yaklaşım, prompt, maskeler, model, seed ve tahmini maliyet.
- Alt: timeline. Original reference, video, character dialogue, foley, ambience, music, subtitles; solo/mute, waveform ve senkron işaretleri.
- Üst: stage router (Import → Analyze → Storyboard → Voice → Animate → Mix → Review → Export) ve durum göstergesi.

### Ekranlar
1. Projects: PDF sürükle-bırak, dil, hedef süre/FPS/çözünürlük, bütçe, local-only kilidi; input hash.
2. Analysis Review: panel/konuşma eşleştirme, tanınmayan karakteri eşleştir veya yeni kimlik oluştur; güven skoru ve orijinal piksel referansı.
3. Character & Location Codex: karakter kimliği, görünüş referansları, scene-specific kıyafet/durum, sabit ses profili, konum ve ışık devamlılığı.
4. Director/Storyboard: shot cards, kaynak panel eşlemeleri, baş/son kare, kamera planı, süre/duygu/SFX. Kilitleme ve shot-level edit.
5. Audio Studio: konuşma provası, duygu varyantları, sesleri seçip sabitleme; kart başına zaman çizelgesi ve mouth shape overlay.
6. Render Queue: CPU/GPU/RAM, VRAM peak, iş sırası, ETA, başarı/başarısızlık, pause/cancel/resume ve seçili planı yeniden üretme.
7. Review: kaynak ve çıktı iki yanında, karakter sadakati, metin, hareket, dudak ve SFX kontrolü. Önceden onaylanmış klipleri değişiklikten koru.
8. Export: önce pilot; ardından 60 sn ve bölüm. MP4, isteğe bağlı SRT ve WAV stem, JSON manifest ve benchmark raporu.

## 3. Non-goals
İlk sürümde yayın platformu, abonelik, sosyal paylaşım, ticari içerik yükleme, hikâyeyi genişletme, sürekli video üretimi veya tüm manga külliyatı otomatik işleme yok. Uzun bölüm otomasyonu pilot kriterleri geçmeden başlatılmaz.
