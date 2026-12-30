# Proje Kuralları

1. **Mock Veri Yasak:** Ekranda görünen her sayı (satır sayısı, coverage yüzdesi, süre, mutation skoru, derlenme oranı) gerçek Python çalıştırmasından gelecek. Sabit veya uydurma sayı yazmak kesinlikle yasaktır.
2. **LLM / ChatGPT API Yasak:** Test case üretirken hiçbir LLM API'si kullanılmayacak; yalnızca deneme-yanılma ile öğrenen gerçek RL algoritması (`gymnasium` + `stable-baselines3`) kullanılacak.
3. **Veri Sızıntısı (Data Leakage) Kuralı:**
   - Ödül fonksiyonu ayarı: sadece `TestGenEvalLite`
   - RL ajanının asıl eğitimi ve temel deneyler: sadece `TestGenEval`
   - Bağımsız dış test: sadece `HumanEval` ve `67_Phython_Code_Small_DataSet`
4. **Hata ve Çökme Koruması:** Kullanıcı bozuk veya sonsuz döngülü kod yapıştırsa bile program asla çökmeyecek. Kullanıcı/test kodları ana uygulamada değil, zaman aşımı (timeout) korumalı ayrı alt süreçte (`subprocess`) çalışacak ve ekranda düzgün uyarı gösterilecek.
5. **Mimari ve Kalite:** Backend N-Katmanlı mimari (`domain`, `application`, `infrastructure`, `api`) ve tasarım kalıpları (`Factory`, `Strategy`, `Singleton`, `Repository`) ile yazılacak. Kod tekrarı olmayacak, SQLite veritabanı normalize (3NF) olacak.
6. **Sade Mühendislik Tasarımı:** Gradyan renkler, parlayan neon kutular, süslü kartlar, cam efektleri ve emojiler yasaktır. Arayüz VS Code gibi düz, 1px keskin çizgili, açık/koyu gri tonlu, tamamen kod ve veri odaklı olacak.