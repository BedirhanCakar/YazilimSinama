# Proje Mühendislik ve Tasarım Kuralları
1. SIFIR MOCK VERİ: Hiçbir servis, endpoint veya arayüz bileşeni sabit/uydurma coverage, metrik, mutation score veya graph verisi dönemez. Her değer gerçek AST, radon, coverage.py ve RL ortamı çıktısı olmak zorundadır.
2. LLM YASAĞI: Test case üretimi ve coverage optimizasyonunda hiçbir LLM API'si veya prompt çağrısı kullanılmayacak; yalnızca Gymnasium + Stable-Baselines3 RL ajanı kullanılacak.
3. ÇÖKME KORUMASI: Kullanıcı kodu ve üretilen testler asla ana Python sürecinde exec() edilmeyecek; her zaman timeout korumalı izole subprocess içinde çalıştırılacak.
4. UI/UX KISITLARI: Gradyan, neon renk, parlak gölge, emoji ve pazarlama kartı düzeni yasaktır. VS Code / JetBrains tarzı yüksek yoğunluklu, 1px kenarlıklı, Monospace kod odaklı profesyonel mühendislik arayüzü yapılacaktır.
5. MİMARİ: N-Katmanlı mimari (domain, application, infrastructure, api) korunacak, her özellik tamamlandığında gerçek pytest doğrulaması çalıştırılacaktır.