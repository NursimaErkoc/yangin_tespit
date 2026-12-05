Doğrulama eşikleriyle; seed ortalaması ± std. 'Temiz' = train/val'de phash Hamming uzaklığı ≤ k olan benzeri bulunmayan test görüntüleri.

| Model | Test alt kümesi | n | Doğruluk | Makro-F1 | Yangın duyarlılığı | Duman duyarlılığı |
|---|---|---|---|---|---|---|
| Temel CNN | tüm test | 3824 | 0.798 ± 0.002 | 0.690 ± 0.004 | 0.910 ± 0.009 | 0.861 ± 0.020 |
| MobileNetV3-L | tüm test | 3824 | 0.932 ± 0.003 | 0.892 ± 0.003 | 0.952 ± 0.007 | 0.961 ± 0.008 |
| ResNet50 | tüm test | 3824 | 0.933 ± 0.003 | 0.893 ± 0.005 | 0.949 ± 0.001 | 0.956 ± 0.012 |
| Temel CNN | temiz (Hamming > 4) | 2377 | 0.814 ± 0.003 | 0.711 ± 0.004 | 0.892 ± 0.010 | 0.908 ± 0.012 |
| MobileNetV3-L | temiz (Hamming > 4) | 2377 | 0.927 ± 0.002 | 0.874 ± 0.004 | 0.947 ± 0.009 | 0.967 ± 0.003 |
| ResNet50 | temiz (Hamming > 4) | 2377 | 0.923 ± 0.007 | 0.870 ± 0.013 | 0.945 ± 0.001 | 0.962 ± 0.015 |
| Temel CNN | temiz (Hamming > 8) | 1990 | 0.808 ± 0.003 | 0.693 ± 0.001 | 0.882 ± 0.012 | 0.915 ± 0.010 |
| MobileNetV3-L | temiz (Hamming > 8) | 1990 | 0.922 ± 0.002 | 0.867 ± 0.004 | 0.941 ± 0.010 | 0.969 ± 0.002 |
| ResNet50 | temiz (Hamming > 8) | 1990 | 0.918 ± 0.007 | 0.863 ± 0.014 | 0.940 ± 0.001 | 0.964 ± 0.014 |

Test görüntülerinin train/val'e en yakın Hamming uzaklığı (n=3824): {'<= 2': 1080, '<= 4': 1447, '<= 6': 1655, '<= 8': 1834, '<= 10': 2030}
