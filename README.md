# Project-anime

> **Bu bir denemedir.** Çalışan ama bitmemiş bir araç; geliştirmesi durduruldu (Aralık 2026). 8 GB ekran kartıyla çıkan sonuç
> hedeflenen anime kalitesine ulaşmadı. Hazır bir ürün değil, fikir ve başlangıç noktası olarak paylaşılıyor.

Bir çizgi roman bölümünü (CBZ, PDF ya da resim klasörü) seslendirilmiş, müzikli, Türkçe altyazılı kısa bir animasyona çevirmeyi deneyen
komut satırı aracı. Paneller videoya konmaz; yalnızca referanstır, her çekim yeniden çizilir.

Depoda çizgi roman sayfası, görsel, ses kaydı, video veya model dosyası yoktur. `series/example.json` uydurma bir örnektir.
Yalnızca kullanma hakkın olan içerikle çalıştır.

## Nasıl çalışır

| Aşama | Ne yapar | Araç |
|---|---|---|
| Okuma | panelleri ayırır, balonları bulur, metni ve konuşanı okur | RT-DETR, çevrimiçi dil modeli |
| Temizlik | balon ve ses yazılarını siler | LaMa, Real-ESRGAN |
| Yönetmenlik | bölümü okur, çekimleri yazar; hız çizgisi, titreme ve panel şeklini harekete çevirir, planı denetler | çevrimiçi dil modeli |
| Ses | satırın duygusuna göre seslendirir, dinleyip zayıf olanı yeniden oynar | Chatterbox, Whisper |
| Portre | karakteri sahnedeki kıyafetiyle bir kez çizer, bütün çekimlerde kullanır | MiniMax H3 |
| Çekim | her çekimi 960x544 olarak üretir, dudakları sese uydurur | MiniMax H3 Ref2VA, ComfyUI |
| Efekt ve müzik | sahneye göre üretir, konuşma altında kısar | Stable Audio, ACE-Step |
| Eleştirmen | bitmiş sahneyi video olarak izler, zayıf yerleri yeniden çektirir | video izleyebilen bir model |

## Gerekenler

- Linux, FFmpeg, `uv`, Tesseract ve `~/AI/ComfyUI` altında kendi ortamıyla kurulu ComfyUI (yol `config.toml` içinde)
- En az 8 GB VRAM'li NVIDIA kart, 16 GB RAM ve geniş takas alanı, modeller için yaklaşık 95 GB disk
- Okuma ve yönetmenlik için bir komut: Antigravity (`agy`), `claude` ya da `opencode`. **Paneller seçtiğin hizmete gönderilir.**
  Video izleme ve ses dinleme yalnızca `agy` ile çalışır.

## Kullanım

```bash
scripts/download_models.sh            # modeller
scripts/setup.sh                      # Python ortamları
./anime doctor --graphs               # her şey yerinde mi

./anime research --title "Seri adı"   # karakter dosyasını taslak yazar (ya da series/example.json'ı kopyala)
./anime cast <karakter> ears:p016     # karaktere ses ver
./anime --config config.fast.toml run 1 --source bolum.pdf --panels 1-9
./anime --config config.fast.toml chapter 1 --source bolum.pdf
```

Yarıda kalan iş aynı komutla sürer. `script.json` ve `storyboard.json` elle düzeltilebilir.

## Bilinen sınırlar

- RTX 4060 Laptop'ta (8 GB) 5 saniyelik çekim yaklaşık 3 dakika; yeniden çekimlerle bir bölümün saatler sürmesi beklenir. Baştan sona bir bölüm hiç tamamlanmadı.
- Hızlı harekette titreme ve bulanıklık olur; yüzler ve mekân çekimler arasında kayabilir. Eleştirmen döngüsü tam bir bölümde denenmedi.
- Çekim 8-9 GB bellek ve takas kullanır. `[limits]` değerlerini düşürmek masaüstünün kapanmasına yol açabilir.
- Çevrimiçi modellerin kotası yoğun kullanımda dolar.

Testler (model gerekmez): `.venv/bin/python -m pytest -q`

## Lisans notu

Modellerin ve seslerin kendi lisansları geçerlidir. `cast` komutunun indirdiği EARS kayıtları CC BY-NC 4.0'dır: ticari kullanım yok, kaynak belirtilir.

## İlk tasarım belgeleri

Uygulamadan önce yazıldılar, bazı kararlar sonradan değişti: [ürün](PRODUCT_DESIGN.md), [panel çıkarımı](FEATURE_EXTRACTION.md),
[mimari](ARCHITECTURE.md), [araçlar](TOOL_RESEARCH.md), [ses](AUDIO_DESIGN.md), [pilot](PILOT_AND_ROADMAP.md).
